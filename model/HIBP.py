import json
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen


def get_password_breaches_count(email: str,api_key: str,user_agent: str = "Arachne-Risk-Model/1.0",timeout: int = 10) -> int:
    """
    Возвращает количество утечек с паролями для email по данным HIBP API v3.
    При любой ошибке или отсутствии утечек возвращает 0.
    """
    try:
        encoded_email = quote(email.strip(), safe="")
        query = urlencode({"truncateResponse": "false"})
        url = f"https://haveibeenpwned.com/api/v3/breachedaccount/{encoded_email}?{query}"

        request = Request(
            url,
            headers={
                "hibp-api-key": api_key,
                "User-Agent": user_agent,
            },
            method="GET",
        )

        with urlopen(request, timeout=timeout) as response:
            breaches = json.loads(response.read().decode("utf-8"))

        if not isinstance(breaches, list):
            return 0

        return sum(
            1 for breach in breaches
            if isinstance(breach, dict) and "Passwords" in breach.get("DataClasses", [])
        )
    except (HTTPError, URLError, TimeoutError, ValueError, TypeError, OSError):
        return 0


if __name__ == "__main__":
    count = get_password_breaches_count("user@example.com", "ВАШ_HIBP_API_KEY")
    print(count)