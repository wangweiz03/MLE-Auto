import os
import time
import random
import glob
from dotenv import load_dotenv
import undetected_chromedriver as uc
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from tqdm import tqdm


class KaggleLeaderboardBot:
    def __init__(self):
        load_dotenv()

        self.username = os.getenv("KAGGLE_USERNAME")
        self.password = os.getenv("KAGGLE_PASSWORD")

        # 下载目录
        self.download_dir = "/root/leaderboards"
        os.makedirs(self.download_dir, exist_ok=True)

        self.screenshot_dir = "debug_screenshots"
        os.makedirs(self.screenshot_dir, exist_ok=True)

        options = uc.ChromeOptions()
        options.page_load_strategy = 'eager'

        # ✅ 关键：服务器必须
        options.add_argument("--headless=new")
        options.add_argument("--no-sandbox")
        options.add_argument("--disable-dev-shm-usage")
        options.add_argument("--window-size=1920,1080")

        # ✅ 下载路径
        prefs = {
            "download.default_directory": self.download_dir,
            "download.prompt_for_download": False,
            "download.directory_upgrade": True,
        }
        options.add_experimental_option("prefs", prefs)

        print("🚀 启动浏览器...")
        self.driver = uc.Chrome(options=options, version_main=146)

        # ✅ 允许 headless 下载（必须）
        self.driver.execute_cdp_cmd(
            "Page.setDownloadBehavior",
            {"behavior": "allow", "downloadPath": self.download_dir}
        )

        self.wait = WebDriverWait(self.driver, 30)

    # =========================
    # 登录
    # =========================
    def login(self):
        print("🌐 打开登录页")
        self.driver.get("https://www.kaggle.com/account/login")

        time.sleep(10)  # 等 CF

        # Email 登录
        email_btn = self.wait.until(
            EC.element_to_be_clickable((By.XPATH, "//button//span[contains(., 'Email')]"))
        )
        self.driver.execute_script("arguments[0].click();", email_btn)

        time.sleep(2)

        email_input = self.wait.until(EC.presence_of_element_located((By.NAME, "email")))
        password_input = self.driver.find_element(By.NAME, "password")

        for c in self.username:
            email_input.send_keys(c)
            time.sleep(random.uniform(0.05, 0.1))

        for c in self.password:
            password_input.send_keys(c)
            time.sleep(random.uniform(0.05, 0.1))

        btn = self.driver.find_element(By.XPATH, "//button[@type='submit']")
        self.driver.execute_script("arguments[0].click();", btn)

        WebDriverWait(self.driver, 60).until(
            lambda d: "login" not in d.current_url
        )

        print("✅ 登录成功")
        time.sleep(5)

    # =========================
    # 下载 leaderboard
    # =========================
    def download_leaderboard(self, comp_id):
        url = f"https://www.kaggle.com/competitions/{comp_id}/leaderboard"
        print(f"📊 Leaderboard: {comp_id}")

        self.driver.get(url)
        time.sleep(6)

        try:
            btn = self.wait.until(
                EC.element_to_be_clickable(
                    (By.XPATH, '//button[@aria-label="Download Leaderboard"]')
                )
            )

            before_files = set(os.listdir(self.download_dir))

            self.driver.execute_script("arguments[0].click();", btn)
            print("⬇️ 点击下载")

            # 等待新文件出现
            for _ in range(20):
                time.sleep(1)
                after_files = set(os.listdir(self.download_dir))
                new_files = after_files - before_files
                if new_files:
                    new_file = new_files.pop()
                    old_path = os.path.join(self.download_dir, new_file)
                    # new_path = os.path.join(self.download_dir, f"{comp_id}.zip")

                    # os.rename(old_path, new_path)
                    print(f"✅ 保存为: {old_path}")
                    return

            print("⚠️ 未检测到下载文件")

        except Exception as e:
            print(f"❌ 下载失败: {comp_id} | {e}")
            self.save_debug_screenshot(comp_id)

    def save_debug_screenshot(self, name):
        path = os.path.join(self.screenshot_dir, f"{int(time.time())}_{name}.png")
        self.driver.save_screenshot(path)

    def close(self):
        self.driver.quit()


# =========================
# 主程序
# =========================
if __name__ == "__main__":
    comps = [x.strip() for x in open("goldbook_competitions.txt")]

    bot = KaggleLeaderboardBot()

    try:
        bot.login()

        for comp_id in tqdm(comps):
            try:
                # 避免重复下载
                save_path = f"/root/leaderboards/{comp_id}.csv"
                if os.path.exists(save_path):
                    continue

                # bot.enable_late_submission(comp_id)
                bot.download_leaderboard(comp_id)

                time.sleep(random.uniform(3, 6))

            except Exception as e:
                print(f"❌ 出错: {comp_id} | {e}")

    finally:
        bot.close()