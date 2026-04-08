#!/usr/bin/env python
"""
Playwright test script for Gobang web interface
"""
import asyncio
from playwright.async_api import async_playwright

async def test_gobang_web():
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        page = await browser.new_page()
        
        # Enable console logging
        page.on("console", lambda msg: print(f"CONSOLE {msg.type}: {msg.text}"))
        page.on("pageerror", lambda err: print(f"PAGE ERROR: {err}"))
        
        print("Opening Gobang web interface...")
        try:
            await page.goto("http://127.0.0.1:5000", timeout=10000)
            print("Page loaded successfully")
        except Exception as e:
            print(f"Failed to load page: {e}")
            await browser.close()
            return
        
        # Check page title
        title = await page.title()
        print(f"Page title: {title}")
        
        # Wait for canvas to be present
        try:
            await page.wait_for_selector("#boardCanvas", timeout=5000)
            print("Board canvas found")
        except Exception as e:
            print(f"Board canvas not found: {e}")
        
        # Check if API is working
        print("\nTesting API endpoints...")
        
        # Test /api/state
        try:
            response = await page.request.get("http://127.0.0.1:5000/api/state")
            print(f"/api/state status: {response.status}")
            if response.ok:
                data = await response.json()
                print(f"Game state: {data}")
        except Exception as e:
            print(f"/api/state error: {e}")
        
        # Test making a move
        print("\nTesting /api/move...")
        try:
            response = await page.request.post(
                "http://127.0.0.1:5000/api/move",
                headers={"Content-Type": "application/json"},
                data='{"row": 7, "col": 7}'
            )
            print(f"/api/move status: {response.status}")
            if response.ok:
                data = await response.json()
                print(f"Move response: {data}")
                if 'error' in data:
                    print(f"ERROR: {data['error']}")
            else:
                text = await response.text()
                print(f"Move error: {text}")
        except Exception as e:
            print(f"/api/move exception: {e}")
        
        # Test /api/policy
        print("\nTesting /api/policy...")
        try:
            response = await page.request.get("http://127.0.0.1:5000/api/policy?sims=50")
            print(f"/api/policy status: {response.status}")
            if response.ok:
                data = await response.json()
                if 'policy' in data:
                    policy = data['policy']
                    print(f"Policy received, length: {len(policy)}")
                    top_indices = sorted(range(len(policy)), key=lambda i: policy[i], reverse=True)[:5]
                    print(f"Top 5 actions: {top_indices} with probs {[round(policy[i], 4) for i in top_indices]}")
                else:
                    print(f"Policy response: {data}")
            else:
                text = await response.text()
                print(f"Policy error: {text}")
        except Exception as e:
            print(f"/api/policy exception: {e}")
        
        # Test reset
        print("\nTesting /api/reset...")
        try:
            response = await page.request.post("http://127.0.0.1:5000/api/reset")
            print(f"/api/reset status: {response.status}")
        except Exception as e:
            print(f"/api/reset exception: {e}")
        
        # Try clicking on the board via JS
        print("\nTesting board click simulation...")
        try:
            result = await page.evaluate("""
                () => {
                    const canvas = document.getElementById('boardCanvas');
                    if (!canvas) return 'No canvas';
                    
                    // Click at center of board (around cell 7,7)
                    const rect = canvas.getBoundingClientRect();
                    const x = rect.left + 20 + 7 * 40; // PADDING=20, CELL_SIZE=40
                    const y = rect.top + 20 + 7 * 40;
                    
                    return `Canvas found, would click at (${x}, ${y})`;
                }
            """)
            print(f"Board check: {result}")
        except Exception as e:
            print(f"Board check error: {e}")
        
        # Check network logs for errors
        print("\nChecking for errors in console...")
        await asyncio.sleep(1)
        
        await browser.close()
        print("\nTest completed")

if __name__ == "__main__":
    asyncio.run(test_gobang_web())