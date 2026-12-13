import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

# Define input variables
run_rate = ctrl.Antecedent(np.arange(0, 16, 1), "run_rate")
wickets = ctrl.Antecedent(np.arange(0, 11, 1), "wickets")

# Define output variable
condition = ctrl.Consequent(np.arange(0, 101, 1), "condition")

# Run rate membership functions
run_rate["low"] = fuzz.trimf(run_rate.universe, [0, 0, 6])
run_rate["medium"] = fuzz.trimf(run_rate.universe, [4, 8, 12])
run_rate["high"] = fuzz.trimf(run_rate.universe, [10, 15, 15])

# Wickets membership functions
wickets["few"] = fuzz.trimf(wickets.universe, [0, 0, 4])
wickets["some"] = fuzz.trimf(wickets.universe, [2, 5, 8])
wickets["many"] = fuzz.trimf(wickets.universe, [6, 10, 10])

# Output membership functions
condition["poor"] = fuzz.trimf(condition.universe, [0, 0, 40])
condition["average"] = fuzz.trimf(condition.universe, [25, 50, 75])
condition["good"] = fuzz.trimf(condition.universe, [60, 100, 100])

# Define fuzzy rules
rule1 = ctrl.Rule(run_rate["low"] & wickets["many"], condition["poor"])
rule2 = ctrl.Rule(run_rate["medium"] & wickets["some"], condition["average"])
rule3 = ctrl.Rule(run_rate["high"] & wickets["few"], condition["good"])
rule4 = ctrl.Rule(run_rate["high"] & wickets["many"], condition["average"])
rule5 = ctrl.Rule(run_rate["low"] & wickets["few"], condition["average"])

# Create control system
system = ctrl.ControlSystem([
    rule1, rule2, rule3, rule4, rule5
])

analysis = ctrl.ControlSystemSimulation(system)

# Give match information
analysis.input["run_rate"] = 8
analysis.input["wickets"] = 3

# Calculate result
analysis.compute()

print("IPL FUZZY LOGIC MATCH ANALYSIS")
print("Run Rate:", 8)
print("Wickets Lost:", 3)
print("Batting Condition Score:", round(analysis.output["condition"], 2))
