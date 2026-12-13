def fuzzy_match_pressure(required_rate, wickets_lost, overs_remaining):

    # Membership values: 0 to 1
    def low(x, a, b):
        return max(0, min(1, (b - x) / (b - a)))

    def high(x, a, b):
        return max(0, min(1, (x - a) / (b - a)))

    # Fuzzification
    rr_high = high(required_rate, 8, 14)
    wickets_high = high(wickets_lost, 3, 8)
    overs_low = low(overs_remaining, 3, 12)

    # Fuzzy rules
    high_pressure = max(
        min(rr_high, wickets_high),
        min(rr_high, overs_low)
    )

    low_pressure = min(
        low(required_rate, 6, 10),
        low(wickets_lost, 2, 7),
        high(overs_remaining, 5, 15)
    )

    medium_pressure = max(
        0, 1 - abs(high_pressure - low_pressure)
    )

    # Defuzzification (weighted average)
    total = low_pressure + medium_pressure + high_pressure

    if total == 0:
        return "Medium Pressure", 50

    score = (
        low_pressure * 20 +
        medium_pressure * 50 +
        high_pressure * 90
    ) / total

    if score < 35:
        return "Low Pressure", round(score, 2)
    elif score < 65:
        return "Medium Pressure", round(score, 2)
    else:
        return "High Pressure", round(score, 2)