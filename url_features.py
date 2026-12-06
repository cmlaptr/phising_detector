import math
import re
from urllib.parse import urlparse
from collections import Counter

def hitung_entropi(text):
    if not text:
        return 0.0
    prob = [n / len(text) for n in Counter(text).values()]
    return -sum(p * math.log2(p) for p in prob)

def ekstrak_fitur_url(url):
    url = str(url).strip()
    target_url = url if url.startswith(("http://", "https://")) else "http://" + url

    try:
        url_parsed = urlparse(target_url)
        domain = url_parsed.netloc
        path = url_parsed.path
    except ValueError:
        # Fallback jika URL kotor/rusak (misal mengandung '[' atau ']' ilegal)
        clean_url = target_url.replace("[", "").replace("]", "")
        parts = clean_url.split("/", 3)
        domain = parts[2] if len(parts) > 2 else clean_url
        path = "/" + parts[3] if len(parts) > 3 else ""

    # Cek apakah domain menggunakan alamat IP mentah
    punya_ip = 1 if re.search(r"\b\d{1,3}(\.\d{1,3}){3}\b", domain) else 0
    # Cek apakah menggunakan HTTPS
    pakai_https = 1 if url.startswith("https://") else 0

    return {
        "panjang_url": len(url),
        "panjang_domain": len(domain),
        "panjang_path": len(path),
        "jumlah_titik": url.count("."),
        "jumlah_strip": url.count("-"),
        "jumlah_slash": url.count("/"),
        "ada_simbol_at": 1 if "@" in url else 0,
        "jumlah_tanda_tanya": url.count("?"),
        "jumlah_angka": sum(c.isdigit() for c in url),
        "punya_ip": punya_ip,
        "pakai_https": pakai_https,
        "entropi_domain": round(hitung_entropi(domain), 4)
    }