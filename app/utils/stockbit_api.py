import requests
from datetime import datetime
import pytz

# Konfigurasi
headers = {
    "Authorization": "Bearer eyJhbGciOiJSUzI1NiIsImtpZCI6IjU3MDc0NjI3LTg4MWItNDQzZC04OTcyLTdmMmMzOTNlMzYyOSIsInR5cCI6IkpXVCJ9.eyJkYXRhIjp7InVzZSI6Im11aGFtbWFkc2FiaWxhcnIiLCJlbWEiOiJtc3Jvc3lhZG9AZ21haWwuY29tIiwiZnVsIjoiTXVoYW1tYWQgU2FiaWxhciBSIiwic2VzIjoiQ2FzSEo2cnVtdFFuT3FuUiIsImR2YyI6ImUyMTEzNDhiZTk2OGUxNzUzMWVjNGY3ZmYwNTFkODUwIiwidWlkIjozNTcyNTYwLCJjb3UiOiJTRyJ9LCJleHAiOjE3NTE1MTY3NzgsImlhdCI6MTc1MTQzMDM3OCwiaXNzIjoiU1RPQ0tCSVQiLCJqdGkiOiI3MGY2MWZiYi05YTQyLTQ0OTgtYWZhYS0wYzM0YzFhMjEyOGMiLCJuYmYiOjE3NTE0MzAzNzgsInZlciI6InYxIn0.VD49pwZJSx3LMe6NAdKdx2m2p8HGeMjPBtF9aq-LPHUfH6owKohEoC77CJ8I25k4qOgT1K8oJH0-tarJnVZJ-7ZApoyyrREK1VAHCjNnhCLSx0bC6AJeB36TDNn3uuOWkseCjVHHIKI0LYg1ijzIv3IVr0XAcwcl-qA_4-z2rSagizB5G0CtgMAC_4QCZBftbYW4GJ-py06LMSR4K-sKnPGwZ3r5O8J44NDxIribwh9Z6lGA3MIl5lz2M6CKvFRcNLzsu938OlFz6D_IACM8Y2HDlKJU_fL18KWh_ejuEU2KOahAvazxXPe-nE8XFfJPp8X_3tYgqcOSHriLcR3UfA",
    "User-Agent": "Mozilla/5.0",
    "Accept": "application/json",
    "X-Requested-With": "XMLHttpRequest"
}
jakarta_tz = pytz.timezone("Asia/Jakarta")

def fetch_realtime_data(stock_code):
    url = f"https://exodus.stockbit.com/company-price-feed/v2/orderbook/companies/{stock_code}"
    try:
        response = requests.get(url, headers=headers)
        response.raise_for_status()
        data = response.json().get("data", {})

        result = {
            "timestamp": datetime.now(jakarta_tz).strftime("%Y-%m-%d %H:%M:%S"),
            "last_price": data.get("lastprice"),
            "percentage_change": data.get("percentage_change"),
            "high_price": data.get("high"),
            "low_price": data.get("low"),
            "bid": data.get("bid", []),
            "offer": data.get("offer", [])
        }
        return result
    except Exception as e:
        print("Error fetching data:", e)
        return None
