import sys
import os
import traceback
import shutil
import json
import yaml
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import TypedDict, List, Optional, Dict, Any, Set, Tuple
from contextlib import contextmanager

import pandas as pd
import py7zr
import zipfile
import importlib.util
from tqdm.auto import tqdm
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.chrome.options import Options
from dotenv import load_dotenv

from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage
from utils.task import Task
from utils.state import AgentState
from utils.struct import Structure
from utils.chat import OpenAILLMProvider
from utils.prompts import (
    gen_perceiver,
    gen_description, 
    description_info, 
    gen_prepare_script, 
    gen_metric_script, 
    metric_info,
    evolve_description,
    append_info,
    gen_solution_script
)
from tools.summary.summary import summary



# ============================================================================
# Utility Classes
# ============================================================================

@contextmanager
def redirect_stdout_stderr(file_obj):
    """Context manager to redirect stdout and stderr to a file."""
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    
    sys.stdout = file_obj
    sys.stderr = file_obj
    
    try:
        yield
    finally:
        sys.stdout = original_stdout
        sys.stderr = original_stderr


# ============================================================================
# Main NodeExecutor Class
# ============================================================================

class NodeExecutor:
    """Orchestrates downloading, processing, and preparing Kaggle competition data."""
    
    # Supported compressed file extensions
    COMPRESSED_EXTENSIONS = {".zip", ".tar", ".gz", ".tgz", ".tar.gz", ".rar", ".7z"}
    
    def __init__(
        self,
        base_dir: str,
        batch_name: str,
        web_timeout: int,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        todos: List[Task] = None,
        dones: List[Task] = [],
        tools: List[Any] = None
    ) -> None:
        """Initialize the NodeExecutor.
        
        Args:
            base_dir: Base directory for data storage
            batch_name: Name of the batch/processing session
            web_timeout: Timeout for web operations in seconds
            api_key: OpenAI API key
            base_url: Base URL for API calls
            model: Model name for LLM
            tools: List of tools for LLM
        """
        load_dotenv(override=True)
        
        self.structure = Structure(base_dir, batch_name)
        self.tree = ""
        self.csvinfo = pd.read_csv("info.csv")
        self.timeout = web_timeout
        self.driver_1: Optional[webdriver.Chrome] = None
        self.driver_2: Optional[webdriver.Chrome] = None
        
        if tools is None:
            self.tools = []
        else:
            self.tools = ["list_directory_contents", 
                          "get_csv_summary", 
                          "read_txt_md", 
                          "save"]
        self.max_tool_call = 12

        self.llm_provider = OpenAILLMProvider(
            api_key=api_key,
            base_url=base_url,
            model=model
        )
        
        self.llm_provider_tools = OpenAILLMProvider(
            api_key=api_key,
            base_url=base_url,
            model=model,
            tools=tools
        )
        
        self.todos = todos
        self.dones = dones
        self.total = len(self.todos)
        
        with open(self.structure.BASE / "config.yaml", 'r', encoding='utf-8') as file:
            self.format_yaml = yaml.safe_load(file)
            
        self.csv = None
    
    # ========================================================================
    # Core Data Processing Methods
    # ========================================================================
    
    def _is_compressed(self, file_path: Path) -> bool:
        """Check if a file is compressed based on its extension.
        
        Args:
            file_path: Path to the file to check
            
        Returns:
            True if file has a compressed extension, False otherwise
        """
        return file_path.suffix.lower() in self.COMPRESSED_EXTENSIONS
    
    def download(self, comp_id: str, target_dir: Path) -> Dict[str, Any]:
        """Download a Kaggle competition dataset using Kaggle CLI.
        
        Args:
            comp_id: Kaggle competition ID
            target_dir: Directory to save downloaded files
            
        Returns:
            Dictionary with success flag and error message if failed
        """
        try:
            target_dir.mkdir(parents=True, exist_ok=True)
            target_file = target_dir / f"{comp_id}.zip"
            
            print(f"Downloading competition: {comp_id}")
            
            cmd = [
                "uv", "run", "kaggle", "competitions", "download",
                "-c", comp_id,
                "-p", str(target_dir),
                "--force"
            ]
            
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=3600
            )
            
            if result.returncode != 0:
                return {
                    "success": False,
                    "error": f"Kaggle CLI error: {result.stderr}"
                }
            
            # Find and rename downloaded zip file
            zip_files = list(target_dir.glob("*.zip"))
            if not zip_files:
                return {
                    "success": False,
                    "error": f"No zip file found in {target_dir}"
                }
            
            for zip_file in zip_files:
                if zip_file.name != f"{comp_id}.zip":
                    try:
                        zip_file.rename(target_file)
                        break
                    except Exception as e:
                        print(f"Warning: Failed to rename {zip_file}: {e}")
                        continue
            
            print(f"Download completed: {comp_id}")
            return {"success": True, "path": target_file}
            
        except subprocess.TimeoutExpired:
            return {
                "success": False, 
                "error": "Download timeout (3600s exceeded)"
            }
        except Exception as e:
            return {
                "success": False, 
                "error": f"Unexpected error: {e}"
            }
    
    def extract(
        self, 
        compressed_path: Path, 
        dst: Path, 
        recursive: bool = True, 
        already_extracted: Optional[Set[Path]] = None
    ) -> None:
        """Extract compressed files with optional recursive extraction.
        
        Args:
            compressed_path: Path to compressed file
            dst: Destination directory for extraction
            recursive: Whether to recursively extract nested archives
            already_extracted: Set of already processed files to avoid cycles
            
        Raises:
            Exception: If extraction fails
        """
        if already_extracted is None:
            already_extracted = set()

        if compressed_path in already_extracted or not compressed_path.exists():
            return

        print(f"Extracting: {compressed_path.name}")
        
        try:
            # Extract based on file type
            if compressed_path.suffix == ".7z":
                with py7zr.SevenZipFile(compressed_path, mode="r") as ref:
                    ref.extractall(dst)
            elif compressed_path.suffix == ".zip":
                with zipfile.ZipFile(compressed_path, "r") as ref:
                    ref.extractall(dst)
            else:
                print(f"Unsupported compression format: {compressed_path.suffix}")
                return
            
            already_extracted.add(compressed_path)
            compressed_path.unlink()

            # Recursively extract nested archives
            if recursive:
                new_compressed_files = [
                    f for f in dst.iterdir() 
                    if f.is_file() and self._is_compressed(f) and f.exists()
                ]
                
                for file_path in new_compressed_files:
                    if file_path not in already_extracted:
                        self.extract(
                            file_path, 
                            dst, 
                            recursive=True, 
                            already_extracted=already_extracted
                        )

        except Exception as e:
            raise RuntimeError(f"Failed to extract {compressed_path}: {e}") from e
    
    def _generate_tree(
        self, 
        start_path: Path, 
        max_depth: int = 6, 
        current_depth: int = 0, 
        prefix: str = ''
    ) -> None:
        """Generate a tree representation of the directory structure.
        
        Args:
            start_path: Starting directory path
            max_depth: Maximum depth to traverse
            current_depth: Current traversal depth
            prefix: Prefix for tree visualization
        """
        if current_depth > max_depth:
            return
        
        if current_depth == 0:
            self.tree = f"{start_path}/\n"
        else:
            item_type = "/" if start_path.is_dir() else ""
            self.tree += f"{prefix}{start_path.name}{item_type}\n"
        
        if start_path.is_dir() and current_depth < max_depth:
            items = list(start_path.iterdir())
            
            # Handle directories with many items
            if len(items) > 30:
                extension = items[0].suffix if items[0].suffix else "directories"
                display_extension = (
                    extension[1:] if extension.startswith('.') else extension
                )
                self.tree += (
                    prefix + "└── " + 
                    f"*There are {len(items)} {display_extension}*\n"
                )
                return
            
            items.sort(key=lambda x: (not x.is_dir(), x.name.lower()))
            
            for i, item in enumerate(items):
                is_last = (i == len(items) - 1)
                connector = '└── ' if is_last else '├── '
                next_prefix = prefix + ('    ' if is_last else '│   ')
                self._generate_tree(
                    item, 
                    max_depth, 
                    current_depth + 1, 
                    prefix + connector
                )
    
    def get_directory_tree(self, start_path: Path, max_depth: int = 6) -> str:
        """Get tree representation of a directory.
        
        Args:
            start_path: Path to directory
            max_depth: Maximum depth to display
            
        Returns:
            String representation of directory tree
        """
        self.tree = ""
        self._generate_tree(start_path, max_depth)
        return self.tree
    
    # ========================================================================
    # Web Scraping Methods
    # ========================================================================
    
    def _create_driver(self, id) -> webdriver.Chrome:
        """Create and configure Chrome WebDriver for headless browsing.
        
        Returns:
            Configured Chrome WebDriver instance
        """ 
        chrome_options = Options()
        chrome_options.add_argument('--headless')
        chrome_options.add_argument('--no-sandbox')
        chrome_options.add_argument('--disable-dev-shm-usage')
        chrome_options.add_argument('--disable-gpu')
        chrome_options.add_argument('--window-size=1920,1080')
        chrome_options.add_argument('--blink-settings=imagesEnabled=false')
        
        if id == 1:
            self.driver_1 = webdriver.Chrome(options=chrome_options)
        else:
            self.driver_2 = webdriver.Chrome(options=chrome_options)
    
    def _close_driver(self, id) -> None:
        """Close the WebDriver if it exists."""
        if id == 1:
            self.driver_1.quit()
            self.driver_1 = None
        else:
            self.driver_2.quit()
            self.driver_2 = None 
    
    def _extract_content(self, element) -> str:
        """Extract formatted text content from a web element.
        
        Args:
            element: Selenium WebElement
            
        Returns:
            Formatted text content
        """
        content_elements = element.find_elements(
            By.XPATH, 
            ".//h1 | .//h2 | .//h3 | .//h4 | .//h5 | .//h6 | .//p | .//ul | .//pre"
        )
        
        formatted_text = ""
        for elem in content_elements:
            tag_name = elem.tag_name
            text = elem.text.strip()
            
            if not text:
                continue
            
            if tag_name.startswith('h'):
                level = int(tag_name[1])
                formatted_text += f"{'#' * level} {text}\n\n"
            elif tag_name == "p":
                formatted_text += text + "\n\n"
            elif tag_name == "ul":
                list_items = elem.find_elements(By.TAG_NAME, "li")
                for li in list_items:
                    li_text = li.text.strip()
                    if li_text:
                        formatted_text += f"• {li_text}\n"
                formatted_text += "\n"
            elif tag_name == "pre":
                code_elements = elem.find_elements(By.TAG_NAME, "code")
                if code_elements:
                    code_text = code_elements[0].text.strip()
                    if code_text:
                        formatted_text += f"```\n{code_text}\n```\n\n"
                else:
                    formatted_text += f"```\n{text}\n```\n\n"
        
        return formatted_text.strip()
    
    def _get_content_by_id_from_page(self, driver, element_id: str) -> Tuple[Optional[str], Optional[str]]:
        """Get content from a specific element ID from current page.
        
        Args:
            element_id: HTML element ID
            
        Returns:
            Tuple of (content, error_message)
        """
        try:
            timeout = 5 if element_id == "submission-instructions" else self.timeout
            WebDriverWait(driver, timeout).until(
                EC.presence_of_element_located((By.ID, element_id))
            )
            
            element = driver.find_element(By.ID, element_id)
            content = self._extract_content(element)
            return content, None
            
        except Exception as e:
            return None, str(e)
    
    def _get_content_by_style_from_page(self, driver) -> Tuple[Optional[str], Optional[str]]:
        """Get content from element with specific style from current page.
        
        Returns:
            Tuple of (content, error_message)
        """
        try:
            WebDriverWait(driver, self.timeout).until(
                EC.presence_of_element_located(
                    (By.XPATH, "//div[contains(@style, 'min-height: 80px;')]")
                )
            )
            
            element = driver.find_element(
                By.XPATH, "//div[contains(@style, 'min-height: 80px;')]"
            )
            content = self._extract_content(element)
            return content, None
            
        except Exception as e:
            return None, str(e)
    
    # ========================================================================
    # File Loading and Processing Methods
    # ========================================================================
    
    def _load_sample_file(self, filename: str) -> str:
        """Load a sample file from the samples directory.
        
        Args:
            filename: Name of sample file
            
        Returns:
            Content of sample file or empty string if not found
        """
        sample_path = self.structure.BASE / "samples" / filename
        if sample_path.exists():
            with open(sample_path, 'r', encoding='utf-8') as f:
                return f.read()
        return ""
    
    def _clean_code_output(self, message: str) -> str:
        """Clean code output from LLM (remove markdown formatting).
        
        Args:
            code: Raw code string from LLM
            
        Returns:
            Cleaned code string
            
        Raises:
            Exception: If code doesn't contain expected tags
        """
        message = message.strip()
        try:
            # 先分割出最后一个 <code> 之前的所有内容
            parts = message.rsplit("<code>", 1)
            think = parts[0].strip()
            
            # 在剩余部分中寻找 </code> 结束标签
            # split("</code>", 1)[0] 取出标签内部的代码内容
            code = parts[1].split("</code>", 1)[0].strip()
            return think, code
        except Exception:
            raise Exception(
                "Parsing failed: The returned text does not contain "
                "complete wrapping tags <code> and </code>. Please regenerate the code with strict adherence to the format."
            )

    # ========================================================================
    # Module Loading and Preparation Methods
    # ========================================================================
    
    def _load_module(self, module_name: str, file_path: Path):
        """Dynamically load a Python module from a file.
        
        Args:
            module_name: Name to assign to loaded module
            file_path: Path to Python file
            
        Returns:
            Loaded module or None if loading fails
        """
        if not file_path.exists():
            return None
        
        try:
            spec = importlib.util.spec_from_file_location(
                module_name, 
                str(file_path)
            )
            if spec is None or spec.loader is None:
                return None
            
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            spec.loader.exec_module(module)
            return module
            
        except Exception as e:
            print(f"Error loading module {module_name}: {e}")
            if module_name in sys.modules:
                del sys.modules[module_name]
            return None
    
    def get_prepare_function(self, comp_id: str):
        """Get the prepare function from prepare.py.
        
        Args:
            comp_id: Competition ID
            
        Returns:
            Prepare function or None if not found
        """
        prepare_path = self.structure.comp_id_dir(comp_id) / "prepare.py"
        module = self._load_module(f"prepare_{comp_id}", prepare_path)
        
        if module:
            prepare_func = getattr(module, 'prepare', None)
            if callable(prepare_func):
                return prepare_func
        
        return None
    
    def prepare_validation(self, comp_id: str) -> List[str]:
        """Check if required files and directories exist.
        
        Args:
            comp_id: Competition ID
            
        Returns:
            List of missing file names
        """
        files = [
            self.structure.public_dir(comp_id) / "description.txt",
            self.structure.public_dir(comp_id) / "train.csv",
            self.structure.public_dir(comp_id) / "test.csv",
            self.structure.public_dir(comp_id) / "sample_submission.csv",
            self.structure.private_dir(comp_id) / "test_answer.csv"
        ]

        missing = []
        for file in files:
            if not file.is_file():
                missing.append(file.name)
        return missing
    
    def prepare_single_competition(self, comp_id: str) -> Tuple[bool, Optional[str]]:
        """Prepare data for a single competition.
        
        Args:
            comp_id: Competition ID
            
        Returns:
            Tuple of (success_flag, error_message)
        """
        log_file = self.structure.LOGS_PREP_DIR / f"{comp_id}.log"
        
        try:
            with open(log_file, 'w') as log_f:
                with redirect_stdout_stderr(log_f):
                    print(f"Preparing competition: {comp_id}")
                    
                    # Clean and recreate directories
                    for directory in [
                        self.structure.data_dir(comp_id), 
                        self.structure.utils_dir(comp_id)
                    ]:
                        shutil.rmtree(directory, ignore_errors=True)
                    
                    self.structure.data_dir(comp_id).mkdir(parents=True, exist_ok=True)
                    self.structure.public_dir(comp_id).mkdir(exist_ok=True)
                    self.structure.private_dir(comp_id).mkdir(exist_ok=True)
                    self.structure.utils_dir(comp_id).mkdir(exist_ok=True)
                    
                    # Get and execute prepare function
                    prepare_func = self.get_prepare_function(comp_id)
                    if prepare_func is None:
                        raise ValueError("No prepare function found, code inexecutable")
                    
                    prepare_func(
                        self.structure.raw_dir(comp_id),
                        self.structure.public_dir(comp_id),
                        self.structure.private_dir(comp_id)
                    )
                    
                    # Validate preparation
                    missing = self.prepare_validation(comp_id)
                    if missing:
                        raise ValueError(
                            f"Prepare script executed successfully, but failed to "
                            f"pass the file validation: {missing} MISSING. Check your NAMING."
                        )
                    
                    # Copy prepare.py
                    prepare_source = self.structure.comp_id_dir(comp_id) / "prepare.py"
                    if prepare_source.exists():
                        shutil.copy2(
                            prepare_source, 
                            self.structure.utils_dir(comp_id) / "prepare.py"
                        )
                    
                    print(f"Successfully prepared {comp_id}")
                    return True, None
                    
        except Exception as e:
            error_msg = str(e)
            with open(log_file, 'a') as f:
                f.write(f"{error_msg}\n")
                f.write(traceback.format_exc())
            return False, error_msg
    
    def prepare_implement(self, comp_id: str) -> None:
        """Wrapper for prepare_single_competition with logging.
        
        Args:
            comp_id: Competition ID
            
        Raises:
            Exception: If preparation fails
        """
        success_flag, error_msg = self.prepare_single_competition(comp_id)
        log_file = self.structure.LOGS_PREP_DIR / f"{comp_id}.log"
        
        if success_flag:
            # Move log to success directory
            success_log = self.structure.LOGS_PREP_DIR / "success" / f"{comp_id}.log"
            if log_file.exists():
                shutil.move(log_file, success_log)
            
            # Record success
            with open(self.structure.LOGS_PREP_DIR / "success.txt", 'a') as f:
                f.write(f"{comp_id}\n")
            return
        else:
            # Move log to failed directory
            failed_log = self.structure.LOGS_PREP_DIR / "failed" / f"{comp_id}.log"
            if log_file.exists():
                shutil.move(log_file, failed_log)
            
            # Record failure
            with open(self.structure.LOGS_PREP_DIR / "failed.txt", 'a') as f:
                f.write(f"{comp_id}\n")
            
            # Clean up failed competition
            self._cleanup_failed_competition(comp_id)

            raise Exception(error_msg)
    
    def _cleanup_failed_competition(self, comp_id: str) -> None:
        """Clean up directories for a failed competition.
        
        Args:
            comp_id: Competition ID
        """
        for directory in [
            self.structure.data_dir(comp_id), 
            self.structure.utils_dir(comp_id)
        ]:
            shutil.rmtree(directory, ignore_errors=True)
        
        # Recreate empty directories
        self.structure.data_dir(comp_id).mkdir(exist_ok=True)
        self.structure.public_dir(comp_id).mkdir(exist_ok=True)
        self.structure.private_dir(comp_id).mkdir(exist_ok=True)
        self.structure.utils_dir(comp_id).mkdir(exist_ok=True)
            
    # ========================================================================
    # Agent Workflow Integrated Methods
    # ========================================================================
    
    def Download(self, state: AgentState) -> AgentState:
        """Download a single competition.
        
        Args:
            state: Current agent state
            
        Returns:
            Updated agent state
        """
        comp_id = self.todos[0]["name"]
        comp_dir = self.structure.comp_id_dir(comp_id)
        comp_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"\n{'='*60}")
        print(f"[{len(self.dones)+1}/{self.total}] PROCESSING COMPETITION: {comp_id}")
        print(f"{'='*60}")
        print("\nPhase 1: Downloading competition...")
        update = []
        
        target_dir = self.structure.DOWNLOAD_DIR / comp_id
        result = self.download(comp_id, target_dir)
        
        if result["success"]:
            self.todos[0]["download"] = True
            update += [HumanMessage(content="✓ Download completed")]
            print(f"✓ Download completed for {comp_id}")
        else:
            error_msg = result.get('error', 'Unknown error')
            self.todos[0]["errors"].append(
                f"Download dataset failed: {error_msg}"
            )
            update += [HumanMessage(content=f"✗ Download failed: {error_msg}")]
            print(f"✗ Download failed for {comp_id}: {error_msg}")
        
        return {"messages": update}
    
    def Copy(self, state: AgentState) -> AgentState:
        """Prepare data for a single competition by copying and extracting.
        
        Args:
            state: Current agent state
            
        Returns:
            Updated agent state
        """
        print("\nPhase 2: Copying and extracting dataset...")
        comp_id = self.todos[0]["name"]
        log_file = self.structure.LOGS_COPY_DIR / f"{comp_id}.log"
        update = []
        
        try:
            with open(log_file, 'w') as log_f:
                with redirect_stdout_stderr(log_f):
                    print(f"Processing competition: {comp_id}")
                    
                    # Create all necessary directories
                    directories = [
                        self.structure.data_comp_id_dir(comp_id),
                        self.structure.raw_dir(comp_id),
                        self.structure.data_dir(comp_id),
                        self.structure.utils_dir(comp_id),
                        self.structure.public_dir(comp_id),
                        self.structure.private_dir(comp_id),
                        self.structure.evo_dir(comp_id)
                    ]
                    
                    for directory in directories:
                        directory.mkdir(parents=True, exist_ok=True)
                    
                    # Copy and extract data
                    source_zip = self.structure.DOWNLOAD_DIR / comp_id / f"{comp_id}.zip"
                    target_zip = self.structure.raw_dir(comp_id) / f"{comp_id}.zip"
                    
                    if source_zip.exists():
                        shutil.copy2(source_zip, target_zip)
                        self.extract(target_zip, self.structure.raw_dir(comp_id))
                    else:
                        print(f"Warning: Source zip not found: {source_zip}")
            
            # Move log to success directory
            success_log = self.structure.LOGS_COPY_DIR / "success" / f"{comp_id}.log"
            shutil.move(log_file, success_log)
            
            # Record success
            with open(self.structure.LOGS_COPY_DIR / "success.txt", 'a') as file:
                file.write(f"{comp_id}\n")
            
            # Generate tree file
            tree_info = self.get_directory_tree(
                self.structure.raw_dir(comp_id)
            )
            tree_file = self.structure.comp_id_dir(comp_id) / "rawtree.txt"
            with open(tree_file, 'w', encoding='utf-8') as file:
                file.write(tree_info)
                
            # create file info file
            file_file = self.structure.comp_id_dir(comp_id) / "fileinfo.txt"
            open(file_file, 'w', encoding='utf-8')
            
            self.todos[0]["copy"] = True
            update += [HumanMessage(content="✓ Dataset copied and extracted")]
            print(f"✓ Dataset copied and extracted for {comp_id}")
            
        except Exception as e:
            # Record error
            with open(log_file, 'a') as file:
                file.write(f"Error: {e}\n")
                file.write(traceback.format_exc())
            
            # Move log to failed directory
            failed_log = self.structure.LOGS_COPY_DIR / "failed" / f"{comp_id}.log"
            if log_file.exists():
                shutil.move(log_file, failed_log)
            
            # Record failure
            with open(self.structure.LOGS_COPY_DIR / "failed.txt", 'a') as file:
                file.write(f"{comp_id}\n")
            
            # Create empty tree file for failed competitions
            tree_file = self.structure.comp_id_dir(comp_id) / "rawtree.txt"
            with open(tree_file, 'w', encoding='utf-8') as file:
                file.write("Error copying files.")
            
            self.todos[0]["errors"].append(f"Copy dataset failed: {e}")
            update += [HumanMessage(content=f"✗ Copy dataset failed: {e}")]
            print(f"✗ Copy dataset failed for {comp_id}: {e}")
        
        return {"messages": update}

    def Scrape(self, state: AgentState) -> AgentState:
        print("\nPhase 3: Fetching web information...")
        comp_id = self.todos[0]["name"]
        update = []
        info = {}

        print(f"Fetching information for: {comp_id}")

        try:
            match = self.csvinfo[self.csvinfo["Slug"] == comp_id]

            if not match.empty:
                info["overview"] = str(match["Overview"].iloc[0])
                info["dataset"] = str(match["DatasetDescription"].iloc[0])

            # 关键检查
            if info.get("overview") is None and info.get("dataset") is None:
                print(
                    f"✗ CSV information fetching failed for {comp_id}: "
                    "overview and dataset-information Info missing"
                )
                update += [HumanMessage(content=
                                "✗ CSV information fetching failed: "
                                "overview and dataset-information Info missing")]
                return {"messages": update}

            # 保存结果
            info_file = self.structure.comp_id_dir(comp_id) / "webinfo.json"
            with open(info_file, 'w', encoding='utf-8') as f:
                json.dump(info, f, indent=4, ensure_ascii=False)

            self.todos[0]["web_info"] = True
            update += [HumanMessage(content="✓ CSV information fetched")]
            print(f"✓ CSV information fetched for {comp_id}")

        except Exception as e:
            update += [HumanMessage(content=f"✗ CSV information fetching failed: {e}")]
            print(f"✗ CSV information fetching failed for {comp_id}: {e}")

        return {"messages": update}
    
    def deprecated_Scrape(self, state: AgentState) -> AgentState:
        print("\nPhase 3: Scraping web information...")
        comp_id = self.todos[0]["name"]
        overview_url = f"https://www.kaggle.com/competitions/{comp_id}/overview"
        data_url = f"https://www.kaggle.com/competitions/{comp_id}/data"
        update = []
        info = {}

        print(f"Scraping information for: {comp_id}")

        def scrape_overview():
            self._create_driver(1)
            print("Scraping /overview...")
            try:
                self.driver_1.get(overview_url)

                result = {}
                description, desc_error = self._get_content_by_id_from_page(
                    element_id="description", driver=self.driver_1
                )
                result["description"] = description if description else None

                evaluation, eval_error = self._get_content_by_id_from_page(
                    element_id="evaluation", driver=self.driver_1
                )
                result["evaluation"] = evaluation if evaluation else None

                submission, sub_error = self._get_content_by_id_from_page(
                    element_id="submission-instructions", driver=self.driver_1
                )
                result["submission-instructions"] = submission if submission else None

                return result
            finally:
                self._close_driver(1)

        def scrape_data():
            self._create_driver(2)
            print("Scraping /data...")
            try:
                self.driver_2.get(data_url)

                result = {}
                dataset_desc, ds_error = self._get_content_by_style_from_page(driver=self.driver_2)
                if not dataset_desc:
                    dataset_desc, ds_error = self._get_content_by_id_from_page(
                        element_id="dataset-description", driver=self.driver_2
                    )

                result["dataset-description"] = dataset_desc if dataset_desc else None
                return result
            finally:
                self._close_driver(2)

        try:
            with ThreadPoolExecutor(max_workers=2) as executor:
                futures = {
                    executor.submit(scrape_overview): "overview",
                    executor.submit(scrape_data): "data",
                }

                for future in as_completed(futures):
                    page_type = futures[future]
                    result = future.result()
                    info.update(result)

            # 关键检查
            if info.get("description") is None and info.get("evaluation") is None:
                print(
                    f"✗ Web information scraping failed for {comp_id}: "
                    "Description and Evaluation Info missing"
                )
                update += [HumanMessage(content=
                                "✗ Web information scraping failed: "
                                "Description and Evaluation Info missing")]
                return {"messages": update}

            # 保存结果
            info_file = self.structure.comp_id_dir(comp_id) / "webinfo.json"
            with open(info_file, 'w', encoding='utf-8') as f:
                json.dump(info, f, indent=4, ensure_ascii=False)

            self.todos[0]["web_info"] = True
            update += [HumanMessage(content="✓ Web information scraped")]
            print(f"✓ Web information scraped for {comp_id}")

        except Exception as e:
            update += [HumanMessage(content=f"✗ Web information scraping failed: {e}")]
            print(f"✗ Web information scraping failed for {comp_id}: {e}")

        return {"messages": update}
    
    def Perceive(self, state: AgentState) -> AgentState:
        print("\nPhase 4: Perceiving dataset information...")
        comp_id = self.todos[0]["name"]
        update = []
        
        try:
            # update
            if isinstance(state["messages"][-1], ToolMessage):
                if "saved" in state["messages"][-1].content:
                    self.todos[0]["perceive"] = True
                    update += [HumanMessage(content="✓ File info digested")]
                    print(f"✓ File info digested for {comp_id}")
                    return {"messages": update}
                
            tool_messages = [tool_info.content for tool_info in state["messages"][self.todos[0]["msg_begin"]:] if isinstance(tool_info, ToolMessage)]
            if len(tool_messages) > self.max_tool_call:
                raise Exception(f"Tool call times exceeded maximum({self.max_tool_call}), which indicates unsafe deadloop")
            
            # load tree
            tree_file = self.structure.comp_id_dir(comp_id) / "rawtree.txt"
            with open(tree_file, 'r', encoding='utf-8') as file:
                tree_info = file.read()
            
            # provide absolute path
            info_path = self.structure.comp_id_dir(comp_id) / "fileinfo.txt"
            query = [
                SystemMessage(content=gen_perceiver),
                HumanMessage(content=f"Now perform inventory of this directory. FILE TREE:\n{tree_info}\n'fileinfo.txt' PATH:'{info_path}'"),
            ]
            update += query
            
            response = self.llm_provider_tools.query(
                [query[0]] +
                tool_messages + 
                [query[1]]
            )
            
            update += [response]
            
            if hasattr(response, "tool_calls") and response.tool_calls:
                response.tool_calls = [tc for tc in response.tool_calls if tc["name"] in self.tools]
                tool_use = [tc["name"] for tc in response.tool_calls]
                print(f"USING TOOLS: {tool_use}")
            
        except Exception as e:
            update += [HumanMessage(content=f"✗ File info digestion failed halfway: {e}")]
            self.todos[0]["errors"].append(
                f"File info digestion failed: {e}"
            )
            self.todos[0]["perceive"] = True
            print(f"✗ File info digestion for {comp_id} failed halfway: {e}")
            
        return {"messages": update}
        
        
    def Describe(self, state: AgentState) -> AgentState:
        """Generate description for a single competition.
        
        Args:
            state: Current agent state
            
        Returns:
            Updated agent state
        """
        print("\nPhase 5: Generating description...")

        comp_id = self.todos[0]["name"]
        update = []
        
        try:
            # Load web info and tree
            web_file = self.structure.comp_id_dir(comp_id) / "webinfo.json"
            with open(web_file, 'r', encoding='utf-8') as file:
                web_info = json.load(file)
            tree_file = self.structure.comp_id_dir(comp_id) / "rawtree.txt"
            with open(tree_file, 'r', encoding='utf-8') as file:
                tree_info = file.read()
            
            # File Content Perceived
            file_file = self.structure.comp_id_dir(comp_id) / "fileinfo.txt"
            with open(file_file, 'r', encoding='utf-8') as file:
                file_info = file.read()
            
            # Load sample description
            sample_description = self._load_sample_file("sample_description.txt")
            
            # Construct prompt
            # infos = description_info.format(
            #     description=web_info.get('description', ''),
            #     evaluation=web_info.get('evaluation', ''),
            #     submission=web_info.get('submission-instructions', ''),
            #     dataset_description=web_info.get('dataset-description', ''),
            #     tree_info=tree_info,
            #     file_info=file_info
            # )
            infos = description_info.format(
                description=web_info.get('overview', ''),
                dataset_description=web_info.get('dataset', ''),
                tree_info=tree_info,
                file_info=file_info
            )
            
            query = [
                SystemMessage(content=gen_description.format(sample_description=sample_description)), 
                HumanMessage(content=f"Now perform detailed summarization on these TEXTUAL MATERIALS:\n{infos}")
            ]
            update += query
            
            response = self.llm_provider.query(query)
            
            desc_file = self.structure.comp_id_dir(comp_id) / "description.txt"
            with open(desc_file, 'w', encoding='utf-8') as file:
                file.write(response.content)
            
            self.todos[0]["describe"] = True
            update += [response, HumanMessage(content="✓ Description generated")]
            print(f"✓ Description generated for {comp_id}")
                
        except Exception as e:
            update += [HumanMessage(content=f"✗ Description generation failed: {e}")]
            self.todos[0]["errors"].append(
                f"Description generation failed: {e}"
            )
            print(f"✗ Description generation failed for {comp_id}: {e}")

        return {"messages": update}
    
    def Prepare(self, state: AgentState) -> AgentState:
        """Generate prepare script for a single competition.
        
        Args:
            state: Current agent state
            
        Returns:
            Updated agent state
        """
        print("\nPhase 6: Generating prepare script and Preparing...")
        comp_id = self.todos[0]["name"]
        update = []
        
        try:
            # Check description
            desc_file = self.structure.comp_id_dir(comp_id) / "description.txt"
            with open(desc_file, 'r', encoding='utf-8') as f:
                description = f.read()
            
            # Load prepare sample
            prepare_sample = self._load_sample_file("sample_prepare.py")
            
            # Construct prompt
            query = [
                SystemMessage(content=gen_prepare_script.format(prepare_sample=prepare_sample)), 
                HumanMessage(content=
                    f"Now THINK and WRITE the CODE based on the DESCRIPTION:\n{description}\nDO NOT FORGET to wrap the CODE part in <code> and </code>!"
                )
            ]
            update += query
            
            response = self.llm_provider.query(
                [query[0]] + self.todos[0]["prepares"][-2:] + [query[1]] # 只取上一组记录
            )
            
            self.todos[0]["gen_prep"] = True
            update += [response, HumanMessage(content="✓ Prepare script generated")]
            self.todos[0]["prepares"] += [query[1]]
            prepare_file = self.structure.comp_id_dir(comp_id) / "prepare.py"
            with open(prepare_file, 'w', encoding='utf-8') as f:
                f.write(response.content)
            print(f"✓ Prepare script generated for {comp_id}")
            
        except Exception as e:
            update += [HumanMessage(content=f"✗ Prepare script generation failed: {e}")]
            self.todos[0]["retry"] = -1
            self.todos[0]["errors"].append(
                f"Prepare script generation failed: {e}"
            )
            print(f"✗ Prepare script generation failed for {comp_id}: {e}")
            return {"messages": update}
        
        think = "VOID"
        prepare_code = "VOID"
        
        try:
            think, prepare_code = self._clean_code_output(response.content)
            prepare_file = self.structure.comp_id_dir(comp_id) / "prepare.py"
            with open(prepare_file, 'w', encoding='utf-8') as f:
                f.write(prepare_code)
            
            self.prepare_implement(comp_id)
            
            self.todos[0]["prepare"] = True
            update += [HumanMessage(content="✓ Data preparation completed")]
            print(f"✓ Data preparation completed for {comp_id}")
            
            # Response and Feedback
            self.todos[0]["prepares"] += [
                AIMessage(content=think),
                AIMessage(content=prepare_code)                          
            ]
            self.todos[0]["prepares"] += [
                HumanMessage(
                    content="Data preparation successful using the latest code script"
                )
            ]
            
        except Exception as e:
            self.todos[0]["retry"] -= 1
            self.todos[0]["errors"].append(f"✗ Data preparation failed: {e}")
            
            # Response and Feedback
            self.todos[0]["prepares"] += [
                AIMessage(content=think if think != "VOID" else response.content),
                AIMessage(content=prepare_code if prepare_code != "VOID" else str(e))                          
            ]
            self.todos[0]["prepares"] += [
                HumanMessage(content=f"Data preparation failed using the latest code script: {e}")
            ]
            
            if self.todos[0]["retry"] > -1:
                retry_msg = (
                    f"✗ Data preparation failed: {e}\n"
                    f"Retrying (Remaining attempts: {self.todos[0]['retry']})..."
                )
                update += [HumanMessage(content=retry_msg)]
                print(
                    f"✗ Data preparation failed for {comp_id}: {e}\n"
                    f"Retrying (Remaining attempts: {self.todos[0]['retry']})..."
                )
            else:
                update += [HumanMessage(content=f"✗ Data preparation FAILED: {e}")]
                print(f"✗ Data preparation FAILED for {comp_id}: {e}")
        
        return {"messages": update}
    
    def Metric(self, state: AgentState) -> AgentState:
        """Generate metric script for a single competition.
        
        Args:
            state: Current agent state
            
        Returns:
            Updated agent state
        """
        print("\nPhase 7: Generating metric...")
        comp_id = self.todos[0]["name"]
        update = []
        
        try: 
            # Check description
            desc_file = self.structure.public_dir(comp_id) / "description.txt"
            with open(desc_file, 'r', encoding='utf-8') as f:
                description = f.read()
            
            # Check for sample submission
            submission_sample = ""
            submission_path = self.structure.public_dir(comp_id) / "sample_submission.csv"
            if submission_path.exists():
                df = pd.read_csv(submission_path, nrows=2)
                submission_sample = str(df)
                    
            # Check for answer sample
            answer_sample = ""
            answer_path = self.structure.private_dir(comp_id) / "test_answer.csv"
            if answer_path.exists():
                df = pd.read_csv(answer_path, nrows=2)
                answer_sample = str(df)
                    
            # Load metric sample
            metric_sample = self._load_sample_file("sample_metric.py")
            
            # Construct prompt
            infos = metric_info.format(
                description=description,
                submission_sample=submission_sample,
                answer_sample=answer_sample,
            )
            
            query = [
                SystemMessage(content=gen_metric_script.format(metric_sample=metric_sample)), 
                HumanMessage(content=
                    f"Now THINK and WRITE the CODE based on the INFORMATION:\n{infos}\nDO NOT FORGET to wrap the CODE part in <code> and </code>!"
                )
            ]
            update += query
            
            response = self.llm_provider.query(query)
            metric_file = self.structure.utils_dir(comp_id) / "metric.py"
            with open(metric_file, 'w', encoding='utf-8') as file:
                file.write(response.content)
                
            _, metric_code = self._clean_code_output(response.content)
            with open(metric_file, 'w', encoding='utf-8') as file:
                file.write(metric_code)
                
            self.todos[0]["metric"] = True
            update += [response, HumanMessage(content="✓ Metric script generated")]
            print(f"✓ Metric script generated for {comp_id}")

        except Exception as e:
            update += [HumanMessage(content=f"✗ Metric script generation failed: {e}")]
            self.todos[0]["errors"].append(
                f"Metric script generation failed: {e}"
            )
            print(f"✗ Metric script generation failed for {comp_id}: {e}")

        return {"messages": update}
    
    
    # ========================================================================
    # Workflow Management Methods
    # ========================================================================
    
    def Next(self, state: AgentState) -> AgentState:
        """Complete current task and move to next.
        
        Args:
            state: Current agent state
            
        Returns:
            Updated agent state
        """
        current_task = self.todos[0]
        comp_id = current_task["name"]
        
        
        current_task["success"] = all([
            current_task["download"],
            current_task["copy"],
            current_task["web_info"],
            current_task["describe"],
            current_task["prepare"],
            current_task["metric"]
        ])

        print(f"\n✓ Successful for {comp_id}" if current_task["success"] else f"\n✗ Failed for {comp_id}")
        
        # Save preparation history
        preps_file = self.structure.comp_id_dir(comp_id) / "prepares.json"
        preps = []
        
        for idx in range(0, len(current_task["prepares"]), 4):
            if idx + 3 < len(current_task["prepares"]):
                prep_entry = {
                    "description": current_task["prepares"][idx].content,
                    "think": current_task["prepares"][idx + 1].content,
                    "code": current_task["prepares"][idx + 2].content,
                    "feedback": current_task["prepares"][idx + 3].content
                }
                preps.append(prep_entry)
        with open(preps_file, "w", encoding='utf-8') as file:
            json.dump(preps, file, indent=4, ensure_ascii=False)
        
        # Save session logs
        session_file = self.structure.TASK_DIR / f"session-{self.structure.TASK}.txt"
        with open(session_file, "a", encoding='utf-8') as file:
            file.write(f"{'='*15}{comp_id}{'='*15}\n\n")
            for message in state["messages"][current_task["msg_begin"]:]:
                file.write(f"[{type(message).__name__}]\n{message}\n\n\n")
                
        # Move task from todos to dones
        self.dones.append(self.todos.pop(0))
        if self.todos:
            self.todos[0]["msg_begin"] = len(state["messages"])
        
        return {"messages": []}
    
    def _append_info(self, comp_id):
        match = self.csv[self.csv["Name"] == comp_id]
        if not match.empty:
            row = match.iloc[0]
            with open(self.structure.public_dir(comp_id) / "description.txt", "a", encoding="utf-8") as file:
                file.write(append_info.format(
                    modality=row.get('Modality', 'Unknown'),
                    tasktype=row.get('Task', 'Unknown'),
                    filesize=row.get('Final Size', 'Unknown'),
                    cg=row.get('CPU/GPU', 'CPU')
                ))
        else:
            print(f"Competition {comp_id} not found in CSV")
    
    def _create_yaml(self, comp_id):
        data = self.format_yaml.copy()
        with open(self.structure.public_dir(comp_id) / "description.txt", "r", encoding="utf-8") as file:
            description = file.read()
        data["prompt"]["system_message"] = evolve_description.format(description=description)
        with open(self.structure.utils_dir(comp_id) / "config.yaml", "w", encoding="utf-8") as file:
            yaml.dump(data, file, allow_unicode=True, sort_keys=False)
            
    def _create_solution(self, comp_id):
        with open(self.structure.public_dir(comp_id) / "description.txt", "r", encoding="utf-8") as file:
            description = file.read()
        sample_solution = self._load_sample_file("sample_solution.py")
        response = self.llm_provider.query(gen_solution_script.format(
            description = description,
            solution_sample = sample_solution
        ))
        _, solution_code = self._clean_code_output(response.content)
        with open(self.structure.evo_dir(comp_id) / "init.py", "w", encoding="utf-8") as file:
            file.write(solution_code)
            
    def Summarize(self, state: AgentState) -> AgentState:
        """Generate final summary of all processed competitions.
        
        Args:
            state: Current agent state
            
        Returns:
            Updated agent state (unchanged)
        """
        print(f"\n{'='*60}")
        print("FINAL SUMMARY PHASE")
        print(f"{'='*60}")
        
        # summarize
        summary(
            comps_dir_1=self.structure.DATA_DIR,
            comps_dir_2=self.structure.COMP_DIR,
            csv_name=self.structure.TASK_DIR / f"overview-{self.structure.TASK}.csv",
            json_name_1=self.structure.TASK_DIR / f"traj-prep-{self.structure.TASK}.json",
            json_name_2=self.structure.TASK_DIR / f"traj-perv-{self.structure.TASK}.json",
            TIMEOUT=10
        )
        self.csv = pd.read_csv(self.structure.TASK_DIR / f"overview-{self.structure.TASK}.csv")
        
        print(f"\n{'='*60}")
        print("PIPELINE COMPLETE - SUMMARY")
        print(f"{'='*60}")
        print(f"Total competitions processed: {len(self.dones)}")
        
        successful = [task for task in self.dones if task["success"]]
        failed = [task for task in self.dones if not task["success"]]
        
        print(f"\nSuccessful competitions ({len(successful)}):")

        for task in successful:
            self._append_info(task["name"])
            self._create_yaml(task["name"])
            self._create_solution(task["name"])
            
        for task in successful:
            print(f"  - {task['name']}")
                
        print(f"\nFailed competitions ({len(failed)}):")
        for task in failed:
            errors = ', '.join(task['errors']) if task['errors'] else "Unknown error"
            print(f"  - {task['name']}: {errors}")
        
        return {"messages": []}
    
    # ========================================================================
    # Routing Methods
    # ========================================================================
    
    def Router1(self, state: AgentState) -> str:
        """Route based on download status."""
        return "successful" if self.todos[0]["download"] else "failed"
    
    def Router2(self, state: AgentState) -> str:
        """Route based on copy status."""
        return "successful" if self.todos[0]["copy"] else "failed"
    
    def Router3(self, state: AgentState) -> str:
        """Route based on web info status."""
        return "successful" if self.todos[0]["web_info"] else "failed"
    
    def Router4(self, state: AgentState) -> str: # added
        """Route based on file info status."""
        return "successful" if self.todos[0]["perceive"] else "continue"
    
    def Router5(self, state: AgentState) -> str:
        """Route based on describe status."""
        return "successful" if self.todos[0]["describe"] else "failed"
    
    def Router6(self, state: AgentState) -> str:
        """Route based on prepare status."""
        if self.todos[0]["prepare"]:
            return "successful"
        elif self.todos[0]["retry"] > -1:
            return "retry"
        else:
            return "failed"
    
    def Router7(self, state: AgentState) -> str:
        """Route based on remaining todos."""
        return "todo" if self.todos else "done"