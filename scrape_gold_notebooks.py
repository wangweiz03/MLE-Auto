from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.chrome.options import Options
from selenium.common.exceptions import TimeoutException, NoSuchElementException
import time

import re
from kaggle.api.kaggle_api_extended import KaggleApi
from dotenv import load_dotenv

"""
input:  competition-name
output: ./notebook/competition-name/best-solution.ipynb

核心逻辑:
根据 vote 排序，考察 vote top10 notebooks，只爬取其中 金牌 且 vote>15 的任务
"""

class KaggleCodeBestContentScraper:
    def __init__(self):
        load_dotenv(override=True)
        self.wait = None
        self.driver: Optional[webdriver.Chrome] = None 
        self.api = KaggleApi()
        self.api.authenticate()
    
    def _create_driver(self):
        chrome_options = Options()
        chrome_options.page_load_strategy = 'eager'
        chrome_options.add_argument('--headless')
        chrome_options.add_argument('--no-sandbox')
        chrome_options.add_argument('--disable-dev-shm-usage')
        chrome_options.add_argument('--disable-gpu')
        chrome_options.add_argument('--window-size=1920,1080')
        chrome_options.add_argument('--blink-settings=imagesEnabled=false')
        
        self.driver = webdriver.Chrome(options=chrome_options)
        self.wait = WebDriverWait(self.driver, 10)
    
    def _close_driver(self) -> None:
        """Close the WebDriver if it exists."""
        if self.driver is not None:
            self.driver.quit()
            self.driver = None
            self.wait = None
    
    def _to_public_score(self):
        dropdown = self.wait.until(EC.element_to_be_clickable((
            By.XPATH, "//div[@role='combobox' and contains(@aria-label, 'Select Sort')]"
        )))
        dropdown.click()

        print("_to_public_score: dropdown opened")
        
        public_score = self.wait.until(EC.element_to_be_clickable((
            By.XPATH, "//li[.='Most Votes']"
        )))
        public_score.click()
        
        print("_to_public_score: most-votes page selected")
        
        # self.wait.until(EC.presence_of_element_located((
        #     By.XPATH, "//span[contains(text(), 'Score:')]"
        # )))
        
    def _get_best_notebook(self, min_vote=15):
        """
        遍历前10个项目，筛选金牌且票数符合要求的项目。
        优化了定位器以解决 Found 0 的问题。
        """
        try:
            # 1. 增加一个硬等待，确保 JS 渲染完成 (Kaggle 这种重前端页面有时需要)
            time.sleep(2) 
            
            # 2. 使用更通用的 XPath 定位容器：只要是包含 /code/ 链接的列表项
            # 即使 Mui 类名变了，aria-label 和 href 通常是不变的
            xpath_selector = "//li[.//a[contains(@href, '/code/')]]"
            
            self.wait.until(EC.presence_of_element_located((By.XPATH, xpath_selector)))
            notebook_elements = self.driver.find_elements(By.XPATH, xpath_selector)
            
            # 如果还是找不到，尝试定位父级 ul 再找 li
            if not notebook_elements:
                notebook_elements = self.driver.find_elements(By.CSS_SELECTOR, "ul[role='list'] li")

            target_list = notebook_elements[:10]
            print(f"DEBUG: Found {len(target_list)} notebooks to check.")

            if not target_list:
                # 打印当前页面源码片段，方便调试为什么找不到
                print("DEBUG: Page source snippet:", self.driver.page_source[:500])
                return None

            gold_urls = []
            for index, item in enumerate(target_list):
                is_gold = False
                try:
                    # --- A. 检查金牌 (Gold) ---
                    # Kaggle 的金牌图标通常在 alt 属性里明确标注
                    try:
                        item.find_element(By.XPATH, ".//img[contains(@src, '/gold')]")
                        is_gold = True
                    except:
                        is_gold = False

                    if not is_gold:
                        print(f"SKIP: Rank {index+1} is not Gold.")
                        continue

                    # --- B. 提取投票数 ---
                    # 优先寻找包含 'votes' 的属性
                    try:
                        vote_text = item.find_element(By.XPATH, ".//*[contains(@aria-label, 'votes')]").get_attribute("aria-label")
                        votes = int(re.search(r'\d+', vote_text).group())
                    except:
                        # 备选：正则匹配条目文本中的数字（通常投票数在最后几个数字）
                        text_content = item.text.replace(',', '')
                        vote_matches = re.findall(r'\d+', text_content)
                        votes = int(vote_matches[-1]) if vote_matches else 0

                    # --- C. 综合判断 ---
                    if votes > min_vote:
                        print(f"MATCH: Rank {index+1} - Gold with {votes} votes.")
                        link_element = item.find_element(By.XPATH, ".//a[contains(@href, '/code/')]")
                        href = link_element.get_attribute("href")
                        best_url = href.split('?')[0].replace("/comments", "")
                        
                        gold_urls.append((best_url, votes))
                        
                    else:
                        print(f"SKIP: Rank {index+1} - Gold but {votes} votes below limit.")
                        break

                except Exception as e:
                    print(f"Warning: Error parsing item {index}: {e}")
                    continue

            return gold_urls

        except Exception as e:
            print(f"ERROR in _get_best_notebook: {e}")
            return None

    def main(self, comp_id):
        comp_id = comp_id.strip() # 去掉读取文件可能的换行符
        if not comp_id: return

        code_url = f"https://www.kaggle.com/competitions/{comp_id}/code"
        
        try:
            print(f"--- Processing: {comp_id} ---")
            self._create_driver()
            self.driver.get(code_url)
            
            # 1. 切换排序方式 (Most Votes)
            self._to_public_score()
            
            # 2. 获取并验证第一名
            gold_urls = self._get_best_notebook()
            
            for gold_url in gold_urls:
                best_url = gold_url[0]
                votes = gold_url[1]
                if best_url:
                    # 3. 提取 kernel identifier (username/slug)
                    # 匹配 kaggle.com/code/username/notebook-slug
                    match = re.search(r'kaggle\.com/code/([^/]+/[^/?#]+)', best_url)
                    if match:
                        kernel_id = match.group(1)
                        print(f"Downloading: {kernel_id}")
                        self.api.kernels_pull(kernel_id, path=f"./goldbook/{comp_id}/vote:{votes}__{kernel_id.split('/')[1]}")
                        print(f"✓ Successfully pulled for {comp_id}")
                    else:
                        print(f"✗ Could not parse kernel ID from URL: {best_url}")
                else:
                    print(f"○ Skipped {comp_id} due to low votes or no content.")
            
        except Exception as e:
            print(f"✗ Error processing {comp_id}: {e}")
            
        finally:
            self._close_driver()

if __name__ == "__main__":
    comps_id = open("hascode.txt", "r", encoding="utf-8").readlines()
    # sleep-time-detection
    hh = KaggleCodeBestContentScraper()

    from tqdm import tqdm
    for comp_id in tqdm(comps_id):
        hh.main(comp_id)