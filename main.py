"""
=======================================================================
  FACILITY LOCATION PROBLEM UNDER UNCERTAINTY
  Method: Two-Stage Stochastic Programming
  Data:   dynamic_supply_chain_logistics_dataset.csv
=======================================================================
WHAT THIS SCRIPT DOES (high-level):
  You need to decide WHERE to open warehouses/facilities BEFORE
  you know exactly what demand will be. This is the classic
  "here-and-now vs wait-and-see" tradeoff of our stochastic model.

  Stage 1 (here-and-now): Decide WHICH facilities to open.
          You make this decision once, before uncertainty is revealed.

  Stage 2 (wait-and-see): For EACH demand scenario that could happen,
          decide HOW MUCH to ship from each open facility to each
          customer zone.

  The objective: minimize   Fixed_Costs + Expected_Transport_Costs
                            across all scenarios weighted by their
                            probability.
=======================================================================
"""
# ── 0. IMPORTS ────────────────────────────────────────────────────────
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')                   # non-interactive backend for saving
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from pulp import (
    LpProblem, LpMinimize, LpVariable, LpStatus,
    lpSum, value, PULP_CBC_CMD, LpBinary
)
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("  STOCHASTIC FLP – starting")
print("=" * 60)
# ══════════════════════════════════════════════════════════════════════
# BLOCK 1 – DATA LOADING & PREPROCESSING
# ══════════════════════════════════════════════════════════════════════
#
# WHY: The raw CSV has 32,065 hourly rows. For a facility location
#      problem we need daily planning horizons, not hourly ones.
#      We aggregate by date: demand is summed (it accumulates over
#      the day), costs/capacities are averaged.
#
print("\n[1] Loading and aggregating data...")

df = pd.read_csv(
    'dynamic_supply_chain_logistics_dataset.csv'
)
df['timestamp'] = pd.to_datetime(df['timestamp'])
df['date']      = df['timestamp'].dt.date

daily = df.groupby('date').agg(
    demand          = ('historical_demand',         'sum'),   # total daily demand
    shipping_cost   = ('shipping_costs',            'mean'),  # avg transport cost/unit
    capacity        = ('warehouse_inventory_level', 'mean'),  # avg available capacity
    disruption      = ('disruption_likelihood_score','mean'), # disruption risk [0,1]
    delay_prob      = ('delay_probability',         'mean'),  # delay risk [0,1]
    lead_time       = ('lead_time_days',            'mean'),  # avg lead time
).reset_index()

print(f"   Rows after daily aggregation: {len(daily)}")
print(f"   Date range: {daily['date'].min()} → {daily['date'].max()}")
print(f"   Daily demand  — mean: {daily['demand'].mean():>10,.0f}   "
      f"std: {daily['demand'].std():>8,.0f}")
print(f"   Shipping cost — mean: {daily['shipping_cost'].mean():>10.2f}   "
      f"std: {daily['shipping_cost'].std():>8.2f}")
# ══════════════════════════════════════════════════════════════════════
# BLOCK 2 – SCENARIO CONSTRUCTION
# ══════════════════════════════════════════════════════════════════════
# WHY: Stochastic programming needs a FINITE set of scenarios {s}
#      each with a demand value d_s and a probability p_s.
#      We use the empirical distribution: split 1,337 daily
#      observations into 3 terciles (Low / Medium / High demand).
#
#      p_s  = fraction of days that fall in that tercile ≈ 1/3 each
#      d_s  = mean demand within that tercile
#      This is called the "Sample Average Approximation" (SAA).
print("\n[2] Building demand scenarios (SAA from empirical distribution)...")
p33 = daily['demand'].quantile(0.33)
p66 = daily['demand'].quantile(0.66)

conditions = [
    daily['demand'] < p33,
    (daily['demand'] >= p33) & (daily['demand'] < p66),
    daily['demand'] >= p66
]
labels = ['S1_Low', 'S2_Medium', 'S3_High']
daily['scenario'] = np.select(conditions, labels, default='S2_Medium').astype(str)

# For each scenario: probability and representative demand value
scenario_df = daily.groupby('scenario').agg(
    probability   = ('demand', lambda x: round(len(x) / len(daily), 4)),
    demand_mean   = ('demand', 'mean'),
    demand_std    = ('demand', 'std'),
    cost_mean     = ('shipping_cost', 'mean'),
    disruption    = ('disruption', 'mean'),
    delay_prob    = ('delay_prob', 'mean'),
    capacity_mean = ('capacity', 'mean'),
).reset_index().round(4)
# Make sure probabilities sum to 1.0 (fix rounding)
scenario_df['probability'] /= scenario_df['probability'].sum()
print("\n   Scenario table:")
print(scenario_df.to_string(index=False))
# Convert to plain dicts for easy indexing in the model
SCENARIOS     = scenario_df['scenario'].tolist()          # ['S1_Low', ...]
PROB          = dict(zip(scenario_df['scenario'], scenario_df['probability']))
DEMAND        = dict(zip(scenario_df['scenario'], scenario_df['demand_mean']))
DISRUPTION    = dict(zip(scenario_df['scenario'], scenario_df['disruption']))
DELAY         = dict(zip(scenario_df['scenario'], scenario_df['delay_prob']))
SCENARIO_COST = dict(zip(scenario_df['scenario'], scenario_df['cost_mean']))
# ══════════════════════════════════════════════════════════════════════
# BLOCK 3 – PROBLEM SETS & PARAMETERS
# ══════════════════════════════════════════════════════════════════════
#
# WHY: A real FLP has physical facility locations (j) and customer
#      zones (i). Our CSV doesn't have a facility-index column, so
#      we derive realistic parameters directly from the data:
#
#        • 4 candidate facility locations  (J = {0,1,2,3})
#        • 5 customer demand zones         (I = {0,1,2,3,4})
#        • Costs / capacities scaled from the actual CSV statistics
#
print("\n[3] Setting up model parameters from data statistics...")
I = list(range(5))   # customer zones
J = list(range(4))   # candidate facility locations
# --- Fixed opening cost f_j  (Stage 1 cost, paid regardless of demand) ---
# Derived: scale around the mean daily shipping cost × 30 days
# Each facility has a slightly different fixed cost (location premium)
base_fixed = daily['shipping_cost'].mean() * 30
f_j = {
    0: round(base_fixed * 1.00),   # cheapest location
    1: round(base_fixed * 1.15),
    2: round(base_fixed * 1.25),
    3: round(base_fixed * 1.40),   # most expensive
}
# --- Transport cost c_ij  (Stage 2 cost, paid per unit shipped) ---
# Derived from mean shipping cost, varied by distance proxy (i+j index)
mean_c = daily['shipping_cost'].mean()
c_ij = {
    (i, j): round(mean_c * (0.8 + 0.05 * i + 0.08 * j), 2)
    for i in I for j in J
}
# --- Facility capacity Q_j (maximum total units a facility can serve) ---
# Derived: we need each open facility to collectively cover the highest
# demand scenario. With 4 facilities, each needs ~max_demand/4 capacity.
# We add variety: some facilities bigger, some smaller.
max_demand_ever = daily['demand'].max()       # 195,416 units
base_cap = max_demand_ever / len(J)           # fair share per facility
Q_j = {
    0: round(base_cap * 1.3),    # large hub
    1: round(base_cap * 1.6),    # largest hub
    2: round(base_cap * 1.4),    # medium-large
    3: round(base_cap * 0.9),    # smaller regional
}
# --- Demand split per customer zone d_is ---
# Each scenario's total demand is split equally across 5 customer zones
D_is = {
    (i, s): DEMAND[s] / len(I)
    for i in I for s in SCENARIOS
}
print(f"   Facilities J = {J}")
print(f"   Customer zones I = {I}")
print(f"   Fixed costs f_j = {f_j}")
print(f"   Capacity Q_j    = {Q_j}")
print(f"   Scenarios S = {SCENARIOS}")
print(f"   Probabilities = {PROB}")
# ══════════════════════════════════════════════════════════════════════
# BLOCK 4 – BUILD THE TWO-STAGE STOCHASTIC LP MODEL
# ══════════════════════════════════════════════════════════════════════
# VARIABLES:
#   y_j        ∈ {0,1}   Stage 1 – open facility j?  (binary)
#   x_ijs      ≥ 0       Stage 2 – units shipped from j to i in scenario s
# OBJECTIVE:
#   min  Σ_j  f_j * y_j                         ← Stage 1: fixed costs
#      + Σ_s  p_s * Σ_ij  c_ij * x_ijs           ← Stage 2: expected transport
# CONSTRAINTS:
#   (C1)  Σ_j x_ijs ≥ D_is        ∀ i,s   demand must be met in every scenario
#   (C2)  Σ_i x_ijs ≤ Q_j * y_j   ∀ j,s   can't exceed capacity; can't ship
#                                           from a closed facility
#   (C3)  y_j ∈ {0,1}
#   (C4)  x_ijs ≥ 0
print("\n[4] Building stochastic LP model (PuLP)...")

model = LpProblem("FacilityLocation_Stochastic", LpMinimize)

# ── Decision Variables ────────────────────────────────────────────────

# Stage 1: binary facility open/close
y = {j: LpVariable(f"y_{j}", cat=LpBinary) for j in J}

# Stage 2: continuous allocation per (customer, facility, scenario)
x = {
    (i, j, s): LpVariable(f"x_{i}_{j}_{s}", lowBound=0)
    for i in I for j in J for s in SCENARIOS
}
# ── Objective Function ────────────────────────────────────────────────
stage1_cost = lpSum(f_j[j] * y[j] for j in J)
stage2_cost = lpSum(
    PROB[s] * c_ij[i, j] * x[i, j, s]
    for i in I for j in J for s in SCENARIOS
)
model += stage1_cost + stage2_cost, "Total_Expected_Cost"
# ── Constraint C1: Demand satisfaction ───────────────────────────────
# In EVERY scenario, every customer zone must receive enough units.
for i in I:
    for s in SCENARIOS:
        model += (
            lpSum(x[i, j, s] for j in J) >= D_is[i, s],
            f"Demand_zone{i}_scen{s}"
        )
# ── Constraint C2: Capacity + facility link ───────────────────────────
# A facility can only serve demand up to its capacity, and only if open.
for j in J:
    for s in SCENARIOS:
        model += (
            lpSum(x[i, j, s] for i in I) <= Q_j[j] * y[j],
            f"Capacity_fac{j}_scen{s}"
        )
print(f"   Variables:   {len(model.variables())}")
print(f"   Constraints: {len(model.constraints)}")
# ══════════════════════════════════════════════════════════════════════
# BLOCK 5 – SOLVE
# ══════════════════════════════════════════════════════════════════════
#
# CBC (Coin-or Branch & Cut) is a free MILP solver bundled with PuLP.
# It handles the binary y_j variables using branch-and-bound internally.
#
print("\n[5] Solving with CBC solver...")

solver = PULP_CBC_CMD(msg=0, timeLimit=120)
status = model.solve(solver)

print(f"   Solver status : {LpStatus[model.status]}")
print(f"   Objective     : ${value(model.objective):>14,.2f}")
# ══════════════════════════════════════════════════════════════════════
# BLOCK 6 – EXTRACT & DISPLAY RESULTS
# ══════════════════════════════════════════════════════════════════════
print("\n[6] Extracting results...")
# Which facilities are open?
open_facilities = [j for j in J if y[j].varValue and y[j].varValue > 0.5]
closed_facilities = [j for j in J if j not in open_facilities]
fixed_total = sum(f_j[j] * y[j].varValue for j in J)
print(f"\n   ── FACILITY DECISIONS (Stage 1) ──")
for j in J:
    status_str = "OPEN  ✓" if j in open_facilities else "closed ✗"
    print(f"   Facility {j}: {status_str}  |  fixed cost = ${f_j[j]:,.0f}  "
          f"|  capacity = {Q_j[j]:,.0f} product per day")
print(f"\n   Total fixed cost paid : ${fixed_total:>12,.2f}")
# Allocation per scenario
print(f"\n   ── ALLOCATION PER SCENARIO (Stage 2) ──")
scenario_transport = {}
for s in SCENARIOS:
    total_s = sum(
        c_ij[i, j] * x[i, j, s].varValue
        for i in I for j in J
        if x[i, j, s].varValue and x[i, j, s].varValue > 0
    )
    scenario_transport[s] = total_s
    dem_s = DEMAND[s]
    served = sum(
        x[i, j, s].varValue
        for i in I for j in J
        if x[i, j, s].varValue and x[i, j, s].varValue > 0
    )
    print(f"   {s:12s}: transport = ${total_s:>12,.2f}  "
          f"| demand = {dem_s:>10,.0f}  | served = {served:>10,.1f}")
expected_transport = sum(PROB[s] * scenario_transport[s] for s in SCENARIOS)
print(f"\n   E[Transport cost]     : ${expected_transport:>12,.2f}")
print(f"   Total expected cost   : ${value(model.objective):>12,.2f}")
# ══════════════════════════════════════════════════════════════════════
# BLOCK 7 – VALUE OF STOCHASTIC SOLUTION (VSS)
# ══════════════════════════════════════════════════════════════════════
#
# explanation: The VSS measures how much BETTER the stochastic model is
#      compared to naively using only the expected demand.
#
# How it works:
#   1. Solve a "Mean Value Problem" (MVP): replace all 3 scenarios
#      with a single scenario at the overall mean demand.
#   2. Cost_MVP = the total cost you'd get ignoring uncertainty.
#   3. VSS = Cost_MVP − Cost_Stochastic  → the savings from modeling
#      uncertainty properly.
#
print("\n[7] Computing Value of Stochastic Solution (VSS)...")
mean_demand = daily['demand'].mean()
mean_cost   = daily['shipping_cost'].mean()

mvp = LpProblem("MVP", LpMinimize)

y_mvp = {j: LpVariable(f"ym_{j}", cat=LpBinary) for j in J}
x_mvp = {(i, j): LpVariable(f"xm_{i}_{j}", lowBound=0) for i in I for j in J}

mvp += (
    lpSum(f_j[j] * y_mvp[j] for j in J) +
    lpSum(mean_cost * x_mvp[i, j] for i in I for j in J)
)
for i in I:
    mvp += lpSum(x_mvp[i, j] for j in J) >= mean_demand / len(I)
for j in J:
    mvp += lpSum(x_mvp[i, j] for i in I) <= Q_j[j] * y_mvp[j]

mvp.solve(PULP_CBC_CMD(msg=0))

cost_mvp   = value(mvp.objective)
cost_stoch = value(model.objective)
vss        = cost_mvp - cost_stoch
print(f"   Mean-Value (deterministic) cost : ${cost_mvp:>12,.2f}")
print(f"   Stochastic model cost           : ${cost_stoch:>12,.2f}")
print(f"   VSS  (savings)                  : ${vss:>12,.2f}")
if vss > 0:
    print(f"   → Stochastic model saves {vss/cost_mvp*100:.1f}% over ignoring uncertainty")
else:
    print(f"   → Mean-value solution is competitive in this instance")


# ── NEW: SAVE RESULTS TO CSV ──────────────────────────────────────────
print("\n[8] Saving results to CSV...")
results_data = {
    'metric': [],
    'value': [],
    'unit': [] }
# Total cost
results_data['metric'].append('Total_expected_cost')
results_data['value'].append(value(model.objective))
results_data['unit'].append('USD')
# Fixed cost
results_data['metric'].append('Stage1_fixed_cost')
results_data['value'].append(fixed_total)
results_data['unit'].append('USD')
# Expected transport
results_data['metric'].append('Expected_transport_cost')
results_data['value'].append(expected_transport)
results_data['unit'].append('USD')
# VSS
results_data['metric'].append('Value_of_Stochastic_Solution')
results_data['value'].append(vss)
results_data['unit'].append('USD')
# Open facilities
results_data['metric'].append('Open_facilities')
results_data['value'].append(str(open_facilities))
results_data['unit'].append('')
# Per scenario transport
for s in SCENARIOS:
    results_data['metric'].append(f'Transport_cost_{s}')
    results_data['value'].append(scenario_transport[s])
    results_data['unit'].append('USD')
# Scenario probabilities
for s in SCENARIOS:
    results_data['metric'].append(f'Probability_{s}')
    results_data['value'].append(PROB[s])
    results_data['unit'].append('')
# Scenario demands
for s in SCENARIOS:
    results_data['metric'].append(f'Demand_{s}')
    results_data['value'].append(DEMAND[s])
    results_data['unit'].append('units')
df_results = pd.DataFrame(results_data)
df_results.to_csv('flp_results.csv', index=False)
print("   Saved → flp_results.csv")
# ══════════════════════════════════════════════════════════════════════
# BLOCK 8 – SEPARATE VISUALISATIONS (one file per chart)
# ══════════════════════════════════════════════════════════════════════
print("\n[9] Generating individual graphs...")
# Use a non-interactive backend (already set) and create separate figures
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
# Colour palette (same as before)
C_LOW  = '#1D9E75'
C_MED  = '#378ADD'
C_HIGH = '#D85A30'
C_OPEN = '#534AB7'
C_CLOS = '#B4B2A9'
C_STAGE1 = '#3C3489'
C_STAGE2 = '#0F6E56'
SCEN_COLORS = {'S1_Low': C_LOW, 'S2_Medium': C_MED, 'S3_High': C_HIGH}
# ------------------------------------------------------------
# Chart 1: Demand distribution and scenario splits
# ------------------------------------------------------------
fig1, ax1 = plt.subplots(figsize=(8, 5))
ax1.set_title("1. Historical demand distribution & scenario definitions", fontsize=12, pad=10)
ax1.hist(daily['demand'], bins=50, color='#B5D4F4', edgecolor='white', linewidth=0.4)
ax1.axvline(p33, color=C_LOW, lw=2, ls='--', label=f'Low/Med split: {p33/1e3:.0f}k')
ax1.axvline(p66, color=C_HIGH, lw=2, ls='--', label=f'Med/High split: {p66/1e3:.0f}k')
ax1.axvspan(daily['demand'].min(), p33, alpha=0.12, color=C_LOW)
ax1.axvspan(p33, p66, alpha=0.12, color=C_MED)
ax1.axvspan(p66, daily['demand'].max(), alpha=0.12, color=C_HIGH)
for s, col in SCEN_COLORS.items():
    ax1.axvline(DEMAND[s], color=col, lw=1.5, alpha=0.9, linestyle=':')
ax1.set_xlabel("Daily demand (units)", fontsize=10)
ax1.set_ylabel("Number of days", fontsize=10)
ax1.legend(fontsize=9)
ax1.grid(True, linestyle=':', alpha=0.3)
fig1.tight_layout()
fig1.savefig('chart1_demand_distribution.png', dpi=150, bbox_inches='tight')
plt.close(fig1)
print("   Saved → chart1_demand_distribution.png")
print("   📊 What to see: The grey/colored areas show low, medium, high demand days.")
print("      Dashed lines are the boundaries between scenarios. Dotted lines are the")
print("      average demand for each scenario.\n")
# ------------------------------------------------------------
# Chart 2: Scenario probabilities & mean demand
# ------------------------------------------------------------
fig2, ax2 = plt.subplots(figsize=(6, 5))
sc_labels = ['Low (S1)', 'Medium (S2)', 'High (S3)']
sc_probs  = [PROB[s] for s in SCENARIOS]
sc_dem    = [DEMAND[s]/1e3 for s in SCENARIOS]
sc_cols   = [C_LOW, C_MED, C_HIGH]
bars = ax2.bar(sc_labels, sc_probs, color=sc_cols, edgecolor='white', linewidth=0.8, width=0.5)
ax2.set_ylabel("Probability of scenario", fontsize=10, color='#444')
ax2.set_ylim(0, 0.55)
ax2.tick_params(axis='y', labelcolor='#444')
for bar, p in zip(bars, sc_probs):
    ax2.text(bar.get_x() + bar.get_width()/2, p + 0.01, f'{p:.1%}', ha='center', fontsize=9)
ax2b = ax2.twinx()
ax2b.plot(sc_labels, sc_dem, 'o--', color='#3C3489', lw=2, markersize=8, label='Mean demand (k units)')
ax2b.set_ylabel("Mean demand (thousand units)", fontsize=10, color='#3C3489')
ax2b.tick_params(axis='y', labelcolor='#3C3489')
fig2.tight_layout()
fig2.savefig('chart2_scenario_probabilities.png', dpi=150, bbox_inches='tight')
plt.close(fig2)
print("   Saved → chart2_scenario_probabilities.png")
print("   📊 What to see: Each scenario (low/medium/high) occurs about 1/3 of the time.")
print("      The line shows the average demand for that scenario (e.g., High demand")
print("      averages ~190k units).\n")
# ------------------------------------------------------------
# Chart 3: Facility decisions (open/close, cost, capacity)
# ------------------------------------------------------------
fig3, ax3 = plt.subplots(figsize=(8, 5))
fac_labels = [f'Facility {j}' for j in J]
fac_costs  = [f_j[j] for j in J]
fac_caps   = [Q_j[j] for j in J]
fac_open   = [j in open_facilities for j in J]
fac_colors = [C_OPEN if o else C_CLOS for o in fac_open]

bars3 = ax3.bar(fac_labels, fac_costs, color=fac_colors, edgecolor='white', linewidth=0.8, width=0.6)
ax3.set_ylabel("Fixed opening cost ($)", fontsize=10)
ax3.set_xlabel("Facility ID", fontsize=10)
for bar, o in zip(bars3, fac_open):
    label = '✔ OPEN' if o else '✘ closed'
    ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 300, label,
             ha='center', fontsize=9, fontweight='bold', color=C_OPEN if o else '#888')
ax3b = ax3.twinx()
ax3b.plot(fac_labels, fac_caps, 's-', color='#D85A30', lw=2, markersize=8, label='Capacity')
ax3b.set_ylabel("Capacity (units)", fontsize=10, color='#D85A30')
ax3b.tick_params(axis='y', labelcolor='#D85A30')
patch_open = mpatches.Patch(color=C_OPEN, label='Open facility')
patch_closed = mpatches.Patch(color=C_CLOS, label='Closed')
ax3.legend(handles=[patch_open, patch_closed], fontsize=9, loc='upper left')
fig3.tight_layout()
fig3.savefig('chart3_facility_decisions.png', dpi=150, bbox_inches='tight')
plt.close(fig3)
print("   Saved → chart3_facility_decisions.png")
print("   📊 What to see: Green bars = facilities that were opened (pay fixed cost).")
print("      Grey bars = closed. The orange line shows each facility's capacity (how")
print("      many units it can serve per day).\n")
# ------------------------------------------------------------
# Chart 4: Cost breakdown (Stage 1 fixed + Stage 2 transport per scenario)
# ------------------------------------------------------------
fig4, ax4 = plt.subplots(figsize=(9, 5))
categories = ['Stage 1\n(Fixed cost)', 'S1: Low\ntransport', 'S2: Medium\ntransport', 'S3: High\ntransport', 'Total\nexpected']
vals = [fixed_total, scenario_transport['S1_Low'], scenario_transport['S2_Medium'],
        scenario_transport['S3_High'], value(model.objective)]
colors4 = [C_STAGE1, C_LOW, C_MED, C_HIGH, '#2C2C2A']
bars4 = ax4.bar(categories, [v/1e3 for v in vals], color=colors4, edgecolor='white', linewidth=0.8)
ax4.set_ylabel("Cost (thousand $)", fontsize=10)
ax4.set_ylim(0, max([v/1e3 for v in vals]) * 1.1)
for bar, v in zip(bars4, vals):
    ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
             f'${v/1e3:.1f}k', ha='center', fontsize=9)
ax4.grid(axis='y', linestyle=':', alpha=0.4)
fig4.tight_layout()
fig4.savefig('chart4_cost_breakdown.png', dpi=150, bbox_inches='tight')
plt.close(fig4)
print("   Saved → chart4_cost_breakdown.png")
print("   📊 What to see: Fixed cost (stage 1) is the same no matter what demand happens.")
print("      Transport costs vary by scenario: high demand costs more to serve.")
print("      The last bar is the total expected cost = fixed + (prob × transport).\n")
# ------------------------------------------------------------
# Chart 5: Allocation heatmap (how many units flow from which facility to which customer zone)
# ------------------------------------------------------------
fig5, ax5 = plt.subplots(figsize=(12, 6))
n_scen = len(SCENARIOS)
n_fac  = len(J)
n_cust = len(I)
mat = np.zeros((n_cust, n_scen * n_fac))
col_labels = []
for si, s in enumerate(SCENARIOS):
    for j in J:
        col = si * n_fac + j
        col_labels.append(f'{s.split("_")[1]}\nF{j}')
        for i in I:
            v = x[i, j, s].varValue
            mat[i, col] = v if v else 0.0
im = ax5.imshow(mat, cmap='Blues', aspect='auto', interpolation='nearest')
ax5.set_xticks(range(n_scen * n_fac))
ax5.set_xticklabels(col_labels, fontsize=8)
ax5.set_yticks(range(n_cust))
ax5.set_yticklabels([f'Zone {i}' for i in I], fontsize=9)
ax5.set_xlabel("Scenario → Facility", fontsize=10)
ax5.set_ylabel("Customer zone", fontsize=10)
# Add vertical lines between scenarios
for si in range(1, n_scen):
    ax5.axvline(si * n_fac - 0.5, color='white', lw=2)
    # Label the scenario block
    mid = si * n_fac - n_fac / 2 - 0.5
    ax5.text(mid, -0.8, SCENARIOS[si-1], ha='center', fontsize=9, fontweight='bold')
ax5.text(n_scen * n_fac - n_fac/2 - 0.5, -0.8, SCENARIOS[-1], ha='center', fontsize=9, fontweight='bold')
# Annotate non-zero cells
for ii in range(n_cust):
    for jj in range(n_scen * n_fac):
        v = mat[ii, jj]
        if v > 0:
            ax5.text(jj, ii, f'{v/1e3:.1f}k', ha='center', va='center', fontsize=7,
                     color='white' if v > mat.max()*0.6 else '#1a1a2e')
plt.colorbar(im, ax=ax5, label='Units shipped')
fig5.tight_layout()
fig5.savefig('chart5_allocation_heatmap.png', dpi=150, bbox_inches='tight')
plt.close(fig5)
print("   Saved → chart5_allocation_heatmap.png")
print("   📊 What to see: Each column is a (scenario, facility) pair. Each row is a")
print("      customer zone. Color intensity = number of units shipped. White numbers")
print("      show thousands of units. Vertical lines separate the three scenarios.")
print("      For example, under 'High' scenario, Facility 1 sends many units to Zone 0.\n")
# ══════════════════════════════════════════════════════════════════════
# BLOCK 9 – SUMMARY REPORT
# ══════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("  OPTIMISATION SUMMARY")
print("=" * 60)
print(f"  Status              : {LpStatus[model.status]}")
print(f"  Open facilities     : {open_facilities}")
print(f"  Closed facilities   : {closed_facilities}")
print(f"  Stage 1 fixed cost  : ${fixed_total:>12,.2f}")
print(f"  E[Stage 2 transport]: ${expected_transport:>12,.2f}")
print(f"  Total expected cost : ${value(model.objective):>12,.2f}")
print(f"  VSS (savings)       : ${vss:>12,.2f}")
if vss > 0:
    print(f"  Stochastic model saves {vss/cost_mvp*100:.1f}% vs deterministic")
print("=" * 60)
print("\n  Done.\n")
