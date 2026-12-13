from genetic_algorithm import genetic_algorithm

team = "Chennai Super Kings"

best_xi, fitness = genetic_algorithm(team)

print("\n🏏 GENETIC ALGORITHM - BEST PLAYING XI")
print("Team:", team)
print("Fitness Score:", round(fitness, 2))

print("\nSelected Players:")
print(best_xi[["Player", "Role", "Overseas"]].to_string(index=False))

print("\nTotal Players:", len(best_xi))
print("Overseas Players:", (best_xi["Overseas"] == "Yes").sum())