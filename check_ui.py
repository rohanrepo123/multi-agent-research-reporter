from playwright.sync_api import sync_playwright
from pathlib import Path
with sync_playwright() as p:
    browser=p.chromium.launch(channel='msedge',headless=True)
    page=browser.new_page(viewport={'width':1440,'height':1100})
    errors=[]
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto('http://127.0.0.1:8765')
    page.get_by_role('heading',name='Better research starts').wait_for()
    page.screenshot(path=str(Path('dashboard-preview.png').resolve()),full_page=True)
    for name in ['research','comparison','sources','settings']:
        page.goto('http://127.0.0.1:8765/#'+name)
        page.wait_for_timeout(150)
        assert page.locator('h1').count()==1
    page.set_viewport_size({'width':390,'height':844})
    page.goto('http://127.0.0.1:8765/#overview')
    page.wait_for_timeout(200)
    assert page.evaluate('document.documentElement.scrollWidth<=window.innerWidth')
    assert not errors, errors
    print('Desktop pages and mobile layout passed; no JavaScript errors.')
    browser.close()
