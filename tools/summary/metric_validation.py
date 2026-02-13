
from pathlib import Path
import importlib.util
import inspect
import sys
import pandas as pd
import os
import glob
from typing import Optional, Type, Any
from tqdm import tqdm
def _load_module_from_path(module_name: str, file_path: Path) -> Optional[Any]:
    """Dynamically loads a Python module directly from its file path."""
    if not file_path.is_file():
        print(f"Error: File not found: {file_path}")
        return None
    try:
        spec = importlib.util.spec_from_file_location(module_name, str(file_path))
        if spec is None or spec.loader is None:
             print(f"Error: Could not create module spec for: {file_path}", file=sys.stderr)
             return None
        module = importlib.util.module_from_spec(spec)
        # Add to sys.modules BEFORE execution for potential relative imports within the module
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        return module
    except Exception as e:
        print(f"Error loading module {module_name} from {file_path}: {e}", file=sys.stderr)
        if module_name in sys.modules: # Clean up if loading failed
            del sys.modules[module_name]
        return None

def get_metric(competition_name: str, data_dir: str) -> Optional[Type]:
    """Gets the metric class for a specific competition."""

    # Create a unique but valid module name for importlib internal use
    internal_module_name = f"{competition_name.replace('-', '_')}.utils.metric"
    metric_dir = Path(data_dir).parent / "utils" / "metric.py"
    module = _load_module_from_path(internal_module_name, metric_dir)
    if module:
        for name, obj in inspect.getmembers(module):
            # Adjust class check logic as needed (e.g., based on inheritance)
            if inspect.isclass(obj) and name.endswith('Metrics'):
                return obj
        print(f"Warning: No suitable '*Metrics' class found in {internal_module_name}", file=sys.stderr)
    return None

def evaluate_submission(metric, submission_path: Path, data_path: Path) -> dict:
    
    submission_df = pd.read_csv(submission_path)
    data_df = pd.read_csv(data_path)
    score = metric.evaluate(y_true = data_df, y_pred=submission_df)
    
    return {"score": score}

def meva(folders: list = None, csv_name: str = None):
    files = []
    for folder in folders:
        file = os.path.join(folder, 'data/private/test_answer.csv')
        files.append(file)
    error_dirs = {}
    report = []
    
    for file in tqdm(files, desc="Processing files"):
        print(f"\nProcessing file: {file}")
        private_dir = os.path.join(os.path.dirname(file))
        public_dir = os.path.join(os.path.dirname(file), '..', 'public')
        data_dir = os.path.join(os.path.dirname(public_dir), '..', 'data')
        utils_dir = os.path.join(os.path.dirname(public_dir), '..', 'utils')

        # os.makedirs(utils_dir, exist_ok=True)
        score_file_path = os.path.join(utils_dir, 'metric.py')
        
        try:
            test_df = pd.read_csv(os.path.join(private_dir, 'test_answer.csv'))
        except Exception as e:
            print(f"Error reading test_answer.csv: {e}")
            error_dirs[utils_dir] = f"Error reading test_answer.csv: {e}"
            report.append("#"+str(e))
            continue
        
        pred_df = pd.read_csv(os.path.join(public_dir, 'sample_submission.csv'))
        
        metric = get_metric(
            competition_name = utils_dir.split('/')[-2],
            data_dir = data_dir
        )
        try:
            if metric is None:
                raise ImportError("Metric class could not be loaded.")
        except ImportError as e:
            print(f"Error: {e}")
            error_dirs[utils_dir] = str(e)
            report.append("#"+str(e))
            continue
        # print(f"Loaded metric: {metric}")
        try:
            eval_result = evaluate_submission(
                metric=metric(),
                submission_path= Path(os.path.join(public_dir, 'sample_submission.csv')),
                data_path = Path(os.path.join(private_dir, 'test_answer.csv'))
            )
        except Exception as e:
            print(f"Error during evaluation: {e}")
            error_dirs[utils_dir] = str(e)
            report.append("#"+str(e))
            continue
        
        if eval_result['score'] is None:
            print(f"Error: Evaluation returned None score.")
            error_dirs[utils_dir] = "Evaluation returned None score."
            report.append("#"+str(e))
            continue
        
        report.append(f"Evaluation result: {eval_result}")
        print(f"Evaluation result: {eval_result}")
    
    csv = pd.read_csv(csv_name)
    csv['Metric'] = report
    csv.to_csv(csv_name, index=False)
    
    if error_dirs:
        print("\nDirectories with errors during metric loading or evaluation:")
        for dir_path, error_msg in error_dirs.items():
            print(f"{dir_path}: {error_msg}")
    else:
        print("\nAll directories processed successfully.")

if __name__ == "__main__":
    pass