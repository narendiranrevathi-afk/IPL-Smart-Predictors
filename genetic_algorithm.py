import os
import random
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
SQUAD_FILE = os.path.join(BASE_DIR, "ipl_2026_data", "squads.csv")


def load_player_data():
    squad = pd.read_csv(SQUAD_FILE)
    batting = pd.read_csv(
        os.path.join(DATA_DIR, "player_batting_stats.csv")
    )
    bowling = pd.read_csv(
        os.path.join(DATA_DIR, "player_bowling_stats.csv")
    )

    batting = batting.groupby("Batter", as_index=False).agg({
        "Runs": "sum",
        "Strike_Rate": "mean"
    })

    bowling = bowling.groupby("Bowler", as_index=False).agg({
        "Wickets": "sum",
        "Economy": "mean"
    })

    players = squad.merge(
        batting, left_on="Player", right_on="Batter", how="left"
    )

    players = players.merge(
        bowling, left_on="Player", right_on="Bowler", how="left"
    )

    players["Runs"] = players["Runs"].fillna(0)
    players["Strike_Rate"] = players["Strike_Rate"].fillna(0)
    players["Wickets"] = players["Wickets"].fillna(0)
    players["Economy"] = players["Economy"].fillna(10)

    return players


def calculate_fitness(xi):
    score = 0

    for _, player in xi.iterrows():
        score += min(player["Runs"] / 100, 10)
        score += min(player["Strike_Rate"] / 20, 10)
        score += min(player["Wickets"], 10) * 2

        if player["Economy"] > 0:
            score += max(0, 10 - player["Economy"])

        if player["Role"] == "Wicket-Keeper":
            score += 8

        elif player["Role"] == "All-Rounder":
            score += 8

        elif player["Role"] == "Bowler":
            score += 5

    return score


def is_valid_xi(xi):
    if len(xi) != 11:
        return False

    if (xi["Overseas"] == "Yes").sum() > 4:
        return False

    roles = xi["Role"].value_counts()

    batters = roles.get("Batter", 0)
    bowlers = roles.get("Bowler", 0)
    all_rounders = roles.get("All-Rounder", 0)
    keepers = roles.get("Wicket-Keeper", 0)

    if batters < 2 or batters > 5:
        return False

    if bowlers < 3 or bowlers > 5:
        return False

    if all_rounders < 1 or all_rounders > 4:
        return False

    if keepers < 1 or keepers > 2:
        return False

    return True


def create_population(team_players, population_size=40):
    population = []

    for _ in range(population_size * 10):
        xi = team_players.sample(
            n=11,
            replace=False
        )

        if is_valid_xi(xi):
            population.append(xi)

        if len(population) == population_size:
            break

    return population


def genetic_algorithm(team_name, generations=30):
    players = load_player_data()

    team_players = players[
        players["Team"] == team_name
    ].copy()

    if len(team_players) < 11:
        raise ValueError("Team does not have enough players.")

    population = create_population(team_players)

    if not population:
        raise ValueError(
            "Could not create a valid XI. Check the team's squad."
        )

    for generation in range(generations):

        population.sort(
            key=calculate_fitness,
            reverse=True
        )

        new_population = population[:5]

        while len(new_population) < 40:
            parent1, parent2 = random.sample(
                population[:min(20, len(population))], 2
            )

            combined = pd.concat(
                [parent1, parent2]
            ).drop_duplicates(subset="Player")

            if len(combined) >= 11:
                child = combined.sample(n=11)
            else:
                remaining = team_players[
                    ~team_players["Player"].isin(combined["Player"])
                ]

                child = pd.concat([
                    combined,
                    remaining.sample(n=11 - len(combined))
                ])

            if random.random() < 0.2:
                child = team_players.sample(n=11)

            if is_valid_xi(child):
                new_population.append(child)

        population = new_population[:40]

    best_xi = max(population, key=calculate_fitness)

    return best_xi, calculate_fitness(best_xi)