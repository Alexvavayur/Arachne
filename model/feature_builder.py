from collections import defaultdict
from datetime import datetime
from statistics import median, mean, pstdev


def is_success(status):
    if status == "success":
        return True
    else:
        return False


def data_maker(logs):
    groups = defaultdict(list)

    for event in logs:
        timestamp_str = event["timestamp"].replace("Z", "+00:00")
        timestamp = datetime.fromisoformat(timestamp_str)
        ip = event.get("ip_address")
        key = (ip, timestamp.date())
        groups[key].append((event, timestamp))

    results = []

    for (ip, date), group in groups.items():
        total_attempts = len(group)

        accounts = {
            (event.get("account_id") or "").strip()
            for event, _ in group
            if (event.get("account_id") or "").strip()
        }

        user_agents = {
            (event.get("user_agent") or "").strip()
            for event, _ in group
            if (event.get("user_agent") or "").strip()
        }

        failed = sum(
            (event.get("status") or "").strip().lower() == "failure"
            for event, _ in group
        )

        successful = sum(
            is_success(event.get("status"))
            for event, _ in group
        )

        failure_ratio = failed / total_attempts if total_attempts else 0

        timestamps = sorted(timestamp for _, timestamp in group)

        intervals = [
            (timestamps[i + 1] - timestamps[i]).total_seconds()
            for i in range(len(timestamps) - 1)
        ]

        if intervals:
            median_interval = median(intervals)
            mean_interval = mean(intervals)
            max_interval = max(intervals)
            min_interval = min(intervals)
            std_interval = pstdev(intervals)
        else:
            median_interval = None
            mean_interval = None
            max_interval = None
            min_interval = None
            std_interval = None

        attempts_per_account = defaultdict(int)

        for event, _ in group:
            account = (event.get("account_id") or "").strip()
            if account:
                attempts_per_account[account] += 1

        avg_attempts_per_user = (
            mean(attempts_per_account.values())
            if attempts_per_account else 0
        )

        features = {
            "ip_address": ip,
            "date": str(date),
            "NR": total_attempts,
            "NU": len(accounts),
            "FF": failure_ratio,
            "FUA": len(user_agents) / total_attempts if total_attempts else 0,
            "MIT_mean": mean_interval,
            "MIT_median": median_interval,
            "MIT_max": max_interval,
            "MIT_min": min_interval,
            "SIT": std_interval,
            "APU": avg_attempts_per_user,
            "successful_attempts": successful,
            "failed_attempts": failed,
            "unique_user_agents": len(user_agents),
        }

        results.append(features)

    return results
