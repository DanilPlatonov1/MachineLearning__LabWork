import statistics
import time

import httpx

payload = {
    "V1": 1.2487, "V2": -2.6408, "V3": -0.9931, "V4": -0.6074,
    "V5": -1.6725, "V6": -0.1232, "V7": -0.6744, "V8": 0.0673,
    "V9": 0.2096, "V10": 0.7269, "V11": 0.1584, "V12": -1.0297,
    "V13": -1.9334, "V14": 0.2223, "V15": -0.1269, "V16": 1.7885,
    "V17": -0.1721, "V18": -0.4166, "V19": 0.9180, "V20": 0.7895,
    "V21": 0.2770, "V22": -0.3639, "V23": -0.0843, "V24": -0.5511,
    "V25": -0.7015, "V26": -0.4758, "V27": -0.0889, "V28": 0.0215,
    "Amount": 472.92,
}

with httpx.Client(base_url="http://127.0.0.1:8000") as c:
    t = []
    for _ in range(100):
        s = time.perf_counter()
        c.post("/predict", json=payload)
        t.append((time.perf_counter() - s) * 1000)
    q = statistics.quantiles(t, n=100)
    print(f"p50 = {q[49]:.1f} мс, p95 = {q[94]:.1f} мс")