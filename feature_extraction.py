# ====================================================================
# PROJECT: AI CyberScope - Phishing Intelligence Dashboard
# FILE: live_feature_extraction.py
# DESCRIPTION: Core 87-Feature Extraction Pipeline
# ====================================================================

import re
import socket
import requests
import tldextract
import joblib
import pandas as pd
import whois
from datetime import datetime
from bs4 import BeautifulSoup
from urllib.parse import urlparse

# Load original model boundaries to guarantee shape matching
feature_columns = joblib.load("models/feature_columns.pkl")

PHISH_HINTS = [
    "login", "signin", "verify", "account", "secure",
    "bank", "update", "confirm", "password", "paypal",
    "limited", "urgent", "security", "support"
]

SHORTENING_SERVICES = [
    "bit.ly", "tinyurl.com", "goo.gl", "t.co",
    "ow.ly", "is.gd", "buff.ly", "adf.ly"
]

def is_ip_address(hostname):
    try:
        socket.inet_aton(hostname)
        return 1
    except:
        return 0

def count_char(text, char):
    return text.count(char)

def ratio_digits(text):
    if len(text) == 0:
        return 0
    digits = sum(c.isdigit() for c in text)
    return digits / len(text)

def extract_words(text):
    return re.findall(r"[A-Za-z0-9]+", text)

def live_extract_features(url):
    parsed = urlparse(url)
    hostname = parsed.netloc
    path = parsed.path

    ext = tldextract.extract(url)
    domain = ext.domain
    subdomain = ext.subdomain
    suffix = ext.suffix

    features = {}

    # URL FEATURES
    features["length_url"] = len(url)
    features["length_hostname"] = len(hostname)
    features["ip"] = is_ip_address(hostname)
    features["nb_dots"] = count_char(url, ".")
    features["nb_hyphens"] = count_char(url, "-")
    features["nb_at"] = count_char(url, "@")
    features["nb_qm"] = count_char(url, "?")
    features["nb_and"] = count_char(url, "&")
    features["nb_or"] = url.lower().count("or")
    features["nb_eq"] = count_char(url, "=")
    features["nb_underscore"] = count_char(url, "_")
    features["nb_tilde"] = count_char(url, "~")
    features["nb_percent"] = count_char(url, "%")
    features["nb_slash"] = count_char(url, "/")
    features["nb_star"] = count_char(url, "*")
    features["nb_colon"] = count_char(url, ":")
    features["nb_comma"] = count_char(url, ",")
    features["nb_semicolumn"] = count_char(url, ";")
    features["nb_dollar"] = count_char(url, "$")
    features["nb_space"] = count_char(url, " ")
    features["nb_www"] = url.lower().count("www")
    features["nb_com"] = url.lower().count(".com")
    features["nb_dslash"] = url.count("//")
    features["http_in_path"] = 1 if "http" in path.lower() else 0
    features["https_token"] = 1 if "https" in hostname.lower() else 0
    features["ratio_digits_url"] = ratio_digits(url)
    features["ratio_digits_host"] = ratio_digits(hostname)
    features["punycode"] = 1 if "xn--" in url else 0
    features["port"] = 1 if parsed.port else 0
    features["tld_in_path"] = 1 if suffix and suffix in path else 0
    features["tld_in_subdomain"] = 1 if suffix and suffix in subdomain else 0
    features["abnormal_subdomain"] = 1 if len(subdomain.split(".")) > 2 else 0
    features["nb_subdomains"] = len(subdomain.split(".")) if subdomain else 0
    features["prefix_suffix"] = 1 if "-" in domain else 0
    features["random_domain"] = 0
    features["shortening_service"] = 1 if any(s in hostname for s in SHORTENING_SERVICES) else 0
    features["path_extension"] = 1 if "." in path.split("/")[-1] else 0
    features["nb_redirection"] = 0
    features["nb_external_redirection"] = 0

    # WORD FEATURES
    words = extract_words(url)
    host_words = extract_words(hostname)
    path_words = extract_words(path)

    features["length_words_raw"] = len(words)
    features["char_repeat"] = 0
    features["shortest_words_raw"] = min([len(w) for w in words], default=0)
    features["shortest_word_host"] = min([len(w) for w in host_words], default=0)
    features["shortest_word_path"] = min([len(w) for w in path_words], default=0)
    features["longest_words_raw"] = max([len(w) for w in words], default=0)
    features["longest_word_host"] = max([len(w) for w in host_words], default=0)
    features["longest_word_path"] = max([len(w) for w in path_words], default=0)
    features["avg_words_raw"] = sum(len(w) for w in words) / len(words) if words else 0
    features["avg_word_host"] = sum(len(w) for w in host_words) / len(host_words) if host_words else 0
    features["avg_word_path"] = sum(len(w) for w in path_words) / len(path_words) if path_words else 0
    features["phish_hints"] = sum(word in url.lower() for word in PHISH_HINTS)
    
    features["domain_in_brand"] = 0
    features["brand_in_subdomain"] = 0
    features["brand_in_path"] = 0
    features["suspecious_tld"] = 1 if suffix in ["zip", "xyz", "top", "club", "work", "tk"] else 0
    features["statistical_report"] = 0

    # CONTENT FEATURES
    features["nb_hyperlinks"] = 0
    features["ratio_intHyperlinks"] = 0
    features["ratio_extHyperlinks"] = 0
    features["ratio_nullHyperlinks"] = 0
    features["nb_extCSS"] = 0
    features["ratio_intRedirection"] = 0
    features["ratio_extRedirection"] = 0
    features["ratio_intErrors"] = 0
    features["ratio_extErrors"] = 0
    features["login_form"] = 0
    features["external_favicon"] = 0
    features["links_in_tags"] = 0
    features["submit_email"] = 0
    features["ratio_intMedia"] = 0
    features["ratio_extMedia"] = 0
    features["sfh"] = 0
    features["iframe"] = 0
    features["popup_window"] = 0
    features["safe_anchor"] = 0
    features["onmouseover"] = 0
    features["right_clic"] = 0
    features["empty_title"] = 0
    features["domain_in_title"] = 0
    features["domain_with_copyright"] = 0

    try:
        response = requests.get(url, timeout=5, allow_redirects=True)
        soup = BeautifulSoup(response.text, "html.parser")
        links = soup.find_all("a")
        features["nb_hyperlinks"] = len(links)

        internal, external, null_links = 0, 0, 0
        for link in links:
            href = link.get("href")
            if not href or href in ["#", "javascript:void(0)"]:
                null_links += 1
            elif domain in href or href.startswith("/"):
                internal += 1
            else:
                external += 1

        total_links = len(links)
        if total_links > 0:
            features["ratio_intHyperlinks"] = internal / total_links
            features["ratio_extHyperlinks"] = external / total_links
            features["ratio_nullHyperlinks"] = null_links / total_links

        features["nb_extCSS"] = len(soup.find_all("link", rel="stylesheet"))
        features["login_form"] = 1 if soup.find("input", {"type": "password"}) else 0
        features["iframe"] = 1 if soup.find("iframe") else 0
        features["popup_window"] = 1 if ("window.open" in response.text) else 0
        features["onmouseover"] = 1 if ("onmouseover" in response.text.lower()) else 0
        features["right_clic"] = 1 if ("event.button==2" in response.text.lower()) else 0
        
        title = soup.title.string.strip() if soup.title and soup.title.string else ""
        features["empty_title"] = 1 if title == "" else 0
        features["domain_in_title"] = 1 if (domain.lower() in title.lower()) else 0
        features["submit_email"] = 1 if ("mailto:" in response.text.lower()) else 0
    except:
        pass

    # WHOIS + DNS FEATURES
    features["whois_registered_domain"] = 0
    features["domain_registration_length"] = 0
    features["domain_age"] = 0
    features["web_traffic"] = 0
    features["dns_record"] = 0
    features["google_index"] = 0
    features["page_rank"] = 0

    try:
        domain_name = f"{domain}.{suffix}"
        w = whois.whois(domain_name)
        creation_date = w.creation_date
        expiration_date = w.expiration_date

        if isinstance(creation_date, list): creation_date = creation_date[0]
        if isinstance(expiration_date, list): expiration_date = expiration_date[0]

        features["whois_registered_domain"] = 1
        if isinstance(creation_date, datetime):
            age_days = (datetime.now() - creation_date).days
            features["domain_age"] = age_days if age_days > 0 else 3650
        else:
            features["domain_age"] = 3650

        if isinstance(creation_date, datetime) and isinstance(expiration_date, datetime):
            reg_length = (expiration_date - creation_date).days
            if reg_length > 0:
                features["domain_registration_length"] = reg_length
    except:
        pass

    try:
        socket.gethostbyname(hostname)
        features["dns_record"] = 1
    except:
        features["dns_record"] = 0

    # Align into precise serialized pandas shape configuration
    final_features = {}
    for col in feature_columns:
        final_features[col] = features.get(col, 0)

    return pd.DataFrame([final_features])