from playwright.sync_api import sync_playwright

from src.config import ScraperConfig


def fetch_session_cookies(config: ScraperConfig) -> list[dict]:
    with sync_playwright() as p:
        browser = p.firefox.launch(headless=config.headless)
        context = browser.new_context()
        page = context.new_page()

        print("Please authenticate on the browser window.")

        page.goto(config.login_url)
        page.wait_for_url(config.ticket_website_url, timeout=0)
        page.wait_for_load_state("networkidle")

        cookies = context.cookies()
        browser.close()
        return cookies
