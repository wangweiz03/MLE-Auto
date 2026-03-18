import os
import time
import random
from dotenv import load_dotenv
import undetected_chromedriver as uc
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from tqdm import tqdm

# .env 设置登录邮箱和密码

class KaggleLateAutomation:
    def __init__(self):
        load_dotenv()
        self.username = os.getenv("KAGGLE_USERNAME")
        self.password = os.getenv("KAGGLE_PASSWORD")
        
        self.screenshot_dir = "debug_screenshots"
        if not os.path.exists(self.screenshot_dir):
            os.makedirs(self.screenshot_dir)

        # 设置 Chrome 选项
        options = uc.ChromeOptions()
        options.page_load_strategy = 'eager'
        
        # 如果是在服务器运行，仍需开启 headless
        options.add_argument("--headless") 
        options.add_argument("--no-sandbox")
        options.add_argument("--disable-dev-shm-usage")
        options.add_argument("--window-size=1920,1080")

        print("🚀 正在启动隐藏特征的 Chrome 浏览器...")
        # uc.Chrome 会自动下载匹配的驱动并完成补丁
        self.driver = uc.Chrome(options=options, version_main=145) 
        
        self.driver.set_page_load_timeout(90)
        self.wait = WebDriverWait(self.driver, 30)

    def save_debug_screenshot(self, name):
        path = os.path.join(self.screenshot_dir, f"{int(time.time())}_{name}.png")
        self.driver.save_screenshot(path)
        print(f"📸 截图已保存: {path}")

    def login(self):
        try:
            print("🌐 访问 Kaggle 登录页面...")
            self.driver.get("https://www.kaggle.com/account/login")
            
            print("⏳ 等待 Cloudflare 验证...")
            time.sleep(10) 

            print("📧 点击 Email 登录选项...")
            # 修正 XPath 确保点击到按钮
            email_button = self.wait.until(
                EC.element_to_be_clickable((By.XPATH, "//button//span[contains(., 'Email')]"))
            )
            self.driver.execute_script("arguments[0].click();", email_button)
            time.sleep(2)

            print("⌨️ 输入账户信息...")
            email_input = self.wait.until(EC.presence_of_element_located((By.NAME, "email")))
            for char in self.username:
                email_input.send_keys(char)
                time.sleep(random.uniform(0.05, 0.1))
            
            password_input = self.driver.find_element(By.NAME, "password")
            for char in self.password:
                password_input.send_keys(char)
                time.sleep(random.uniform(0.05, 0.1))
            
            # self.save_debug_screenshot("before_real_click")

            # --- 关键修改：寻找并点击登录按钮，而不是 submit ---
            print("🖱️ 点击登录按钮...")
            sign_in_btn = self.driver.find_element(By.XPATH, "//button[@type='submit' and contains(., 'Sign In')]")
            self.driver.execute_script("arguments[0].click();", sign_in_btn)

            print("🚀 提交成功，等待跳转 (最多 60s)...")
            # 增加等待时间，因为登录后的跳转可能涉及多次重定向
            long_wait = WebDriverWait(self.driver, 60)
            
            # 策略：只要 URL 变成非 login 或者看到了头像就认为成功
            long_wait.until(
                lambda d: "login" not in d.current_url or d.find_elements(By.XPATH, "//img[contains(@alt,'avatar')]")
            )

            print("✅ 登录成功！")
            time.sleep(5) # 稳一手，让主页加载完
            # self.save_debug_screenshot("final_homepage")

        except Exception as e:
            print(f"❌ 运行过程中出错: {str(e)}")
            # self.save_debug_screenshot("login_crash_state")
            raise e

    def enable_late_submission(self, comp_id):
        url = f"https://www.kaggle.com/competitions/{comp_id}"
        print(f"🚩 正在前往比赛页面: {url}")
        self.driver.get(url)
        time.sleep(5)
        # self.save_debug_screenshot("comp_page")

        try:
            # 查找 Late Submission 按钮
            late_btn_xpath = "//button[contains(., 'Late Submission') or contains(., 'Join Competition') or contains(., 'Accept Rules')]"
            late_button = self.wait.until(EC.element_to_be_clickable((By.XPATH, late_btn_xpath)))
            late_button.click()
            print("✅ 已点击 Late Submission")

            # 查找 Accept 按钮
            accept_btn_xpath = "//button[contains(., 'Accept')]"
            accept_button = self.wait.until(EC.element_to_be_clickable((By.XPATH, accept_btn_xpath)))
            accept_button.click()
            print("✅ 已点击 Accept")
            
            time.sleep(2)
            print("🎉 Late Submission 已启用")
        except Exception:
            print("⚠️ 未找到按钮，可能已经启用过或页面结构有变。请检查截图。")
            with open("notnot.txt", "a", encoding="utf-8") as f:
                f.write(comp_id)

    def close(self):
        print("🔌 关闭浏览器...")
        self.driver.quit()

if __name__ == "__main__":
    # 示例比赛 ID
    # [-1001:-1] v
    # [-3000:-1001] v
    # [-5000:-3000] v
    # [-8000:-5000] v
    # [:3000] v
    comps_id = reversed(open("notnot.txt", "r", encoding="utf-8").readlines())
    # comps_id = ["tabular-playground-series-oct-2021", "aerial-cactus-identification", "spaceship-titanic", "titanic"]
    
    bot = KaggleLateAutomation()
    try:
        bot.login()
        for comp_id in tqdm(comps_id):
            bot.enable_late_submission(comp_id)
    finally:
        bot.close()