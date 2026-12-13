print("IPL WHAT-IF SCORE SIMULATOR")

# Get match details
current_score = int(input("Enter current score: "))
overs = float(input("Enter overs completed: "))
wickets = int(input("Enter wickets lost: "))

# Validate inputs
if overs <= 0 or overs > 20:
    print("Enter overs between 0 and 20.")

elif wickets < 0 or wickets >= 10:
    print("Enter wickets between 0 and 9.")

elif current_score < 0:
    print("Score cannot be negative.")

else:
    # Calculate current run rate
    balls_bowled = overs * 6
    run_rate = current_score / overs

    # Calculate remaining overs
    remaining_overs = 20 - overs

    # Estimate final score
    if wickets >= 7:
        future_run_rate = run_rate * 0.75
    elif wickets >= 5:
        future_run_rate = run_rate * 0.90
    else:
        future_run_rate = run_rate

    predicted_score = current_score + (
        future_run_rate * remaining_overs
    )

    print("\nMATCH ANALYSIS")
    print("Current Score:", current_score)
    print("Overs Completed:", overs)
    print("Wickets Lost:", wickets)
    print("Current Run Rate:", round(run_rate, 2))
    print("Remaining Overs:", remaining_overs)
    print("Estimated Final Score:", round(predicted_score))
    