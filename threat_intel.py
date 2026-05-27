# ====================================================================
# PROJECT: AI CyberScope - Phishing Intelligence Dashboard
# FILE: threat_intel.py
# DESCRIPTION: Advanced threat intelligence metrics and visual sandboxing
# ====================================================================

import os
import math
import ssl
import socket
import Levenshtein
from playwright.sync_api import sync_playwright

def calculate_shannon_entropy(hostname):
    """
    Calculates the Shannon Entropy string randomness of a domain 
    to isolate automated or randomly generated algorithm domains (DGAs).
    """
    if not hostname:
        return 0.0
    entropy = 0
    for x in range(256):
        p_x = float(hostname.count(chr(x))) / len(hostname)
        if p_x > 0:
            entropy += - p_x * math.log(p_x, 2)
    return round(entropy, 2)


def check_typosquatting(domain_name):
    """
    Detects if a domain name is closely mimicking a heavily phished 
    global enterprise target using Levenshtein distance arrays.
    """
    TARGET_BRANDS = ["google", "paypal", "microsoft", "netflix", "facebook", "apple", "amazon", "linkedin", "bankofamerica"]
    for brand in TARGET_BRANDS:
        distance = Levenshtein.distance(domain_name.lower(), brand)
        if 0 < distance <= 2:  # Dangerously close, but not an exact match
            return True, brand
    return False, None


def get_ssl_issuer(hostname):
    """
    Inquires directly into the live port 443 socket connection to inspect 
    the active root Authority issuing the site's SSL certificate.
    """
    try:
        context = ssl.create_default_context()
        with socket.create_connection((hostname, 443), timeout=3) as sock:
            with context.wrap_socket(sock, server_hostname=hostname) as ssock:
                cert = ssock.getpeercert()
                for issuer in cert['issuer']:
                    for key, val in issuer:
                        if key == 'organizationName':
                            return val
    except:
        return "Unknown / No Active SSL"
    return "Unknown / No Active SSL"


def capture_live_sandbox_screenshot(url, output_filename="sandbox_capture.png"):
    """
    Spins up an isolated, headless Chromium instance via Playwright 
    to grab a live thumbnail visual layout safely without endangering the host system.
    """
    static_dir = "static"
    if not os.path.exists(static_dir):
        os.makedirs(static_dir)
        
    screenshot_path = os.path.join(static_dir, output_filename)
    
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            context = browser.new_context(
                viewport={"width": 1280, "height": 720},
                user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) CyberScopeThreatHunter/1.0"
            )
            page = context.new_page()
            
            # Tight 7-second navigation barrier to prevent app hanging
            page.goto(url, timeout=7000, wait_until="domcontentloaded")
            page.wait_for_timeout(1000) # Quick buffer for canvas paint
            
            page.screenshot(path=screenshot_path)
            browser.close()
            return screenshot_path
    except Exception as e:
        print(f"Visual Sandbox Exception Logged: {e}")
        return None