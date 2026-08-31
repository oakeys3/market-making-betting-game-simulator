"""
Market-Making & Betting-Game Simulator

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - expected_value
def expected_value(values, probabilities):
    n = len(values)
    ev = 0
    for i in range(n):
        ev += values[i]*probabilities[i]
    
    return ev

# Step 2 - one_reroll_die_value
def one_reroll_die_value(sides):

    values = [i for i in range(1, sides+1)]
    probs = [1/sides] * sides
    ev = expected_value(values, probs)
    reroll = []

    ev_cutoff = int(ev // 1)
    exp_win = 0

    for i in range(sides):
        if values[i] < ev:
            exp_win += ev
        else:
            exp_win += values[i]

    res = {}

    res['value'] = exp_win/sides

    if sides == 1:
        ev_cutoff = 0
        
    res['reroll_faces'] = values[:ev_cutoff]

    return res

# Step 3 - pay_per_reroll_die_game
def pay_per_reroll_die_game(sides, reroll_cost):
    max_val = 0
    thresh = 0
    
    def ev_reroll(thresh):
        return (thresh + sides) / 2 - ((thresh - 1) / (sides - thresh + 1)) * reroll_cost

    for i in range(1, sides + 1):
        val = ev_reroll(i)
        if val > max_val:
            max_val = val
            thresh = i

    return {'threshold': thresh, 'value': max_val}

# Step 4 - red_black_card_game_value
from functools import lru_cache
import time

def red_black_card_game_value(num_red, num_black):
    @lru_cache(maxsize=None)
    def helper(r, b):
        if r == 0:
            return 0
        if b == 0:
            return float(r)

        p_red = r / (r+b)
        p_black = b / (r+b)

        expected_draw = p_red * (1 + helper(r-1, b)) + p_black * (-1 + helper(r, b-1))

        return max(0.0, expected_draw)

    cont = helper(num_red, num_black)

    return {
        'value': cont, 
        'stop_now': cont <= 0.0
        }

# Step 5 - make_quotes
def make_quotes(fair_value, spread_width):
    return {
        'bid': fair_value - spread_width / 2,
        'ask': fair_value + spread_width / 2
    }

# Step 6 - execute_trade
def execute_trade(state, side, bid, ask, size=1):
    if side == 'buy':
        return {
            'cash': state['cash'] + size * ask,
            'inventory': state['inventory'] + -1.0 * size
        }
    else:
        return {
            'cash': state['cash'] - size * bid,
            'inventory': state['inventory'] + float(size)
        }

# Step 7 - mark_to_market_pnl
def mark_to_market_pnl(cash, inventory, settlement_value):
    return cash + inventory * settlement_value

# Step 8 - adverse_selection_loss
import numpy as np

def adverse_selection_loss(fair_value, bid, ask, informed_values, informed_probabilities):
    # TODO: expected loss = E[(v-ask)*1{v>ask}] + E[(bid-v)*1{v<bid}] over informed_values.
    res = 0
    for val, prob in zip(informed_values, informed_probabilities):
        if val < bid:
            res += (bid - val) * prob
        elif val > ask:
            res += (val - ask) * prob 
    
    return res

# Step 9 - uncertainty_spread
def uncertainty_spread(base_spread, uncertainty):
    """Return a spread width >= base_spread that grows with uncertainty."""
    c = 1

    return base_spread + uncertainty * c

# Step 10 - inventory_skewed_quotes
def inventory_skewed_quotes(fair_value, spread_width, inventory, skew_strength):
    base_bid = fair_value - spread_width/2
    base_ask = fair_value + spread_width/2

    c = abs(inventory)

    if inventory > 0:
        bid  = base_bid - skew_strength * c 
        ask = base_ask
    elif inventory < 0:
        ask = base_ask + skew_strength * c 
        bid = base_bid
    else:
        bid = base_bid
        ask = base_ask

    return {
        'bid': bid,
        'ask': ask
    }

# Step 11 - update_fair_value_from_trade
def update_fair_value_from_trade(fair_value, side, bid, ask, adjustment):
    c = 1

    if side == 'buy':
        return fair_value + adjustment * c
    else:
        return fair_value - adjustment * c

# Step 12 - update_remaining_card_value
def update_remaining_card_value(remaining_counts, revealed_value):
    if remaining_counts[revealed_value] == 1:
        del remaining_counts[revealed_value]
    else:
        remaining_counts[revealed_value] -= 1

    total = 0
    for val in remaining_counts.values():
        total += val 
    
    values = []
    probs = []

    for card, count in remaining_counts.items():
        values.append(card)
        probs.append(count/total)

    ev = expected_value(values, probs)

    return {
        'remaining_counts': remaining_counts,
        'expected_value': ev
    }

# Step 13 - run_market_making_episode
def run_market_making_episode(true_value, counterparty_sides, initial_fair_value, config):
    # TODO: loop over counterparty_sides, quote, trade, update beliefs, then settle at true_value.
    initial_quote = make_quotes(initial_fair_value, config['base_spread'])

    bid = initial_quote['bid']
    ask = initial_quote['ask']

    state = {
        'cash': 0,
        'inventory': 0
    }

    fair_value = initial_fair_value

    spread = config['base_spread']

    skew = config['skew_strength']
    uncertainty = config['uncertainty']
    belief_adj = config['belief_adjustment']

    history = []

    for side in counterparty_sides:

        state = execute_trade(state, side, bid, ask)

        spread = uncertainty_spread(spread, uncertainty)

        fair_value = update_fair_value_from_trade(fair_value, side, bid, ask, belief_adj)

        skewed_quote = inventory_skewed_quotes(fair_value, spread, state['inventory'], skew)
        bid = skewed_quote['bid']
        ask = skewed_quote['ask']

        round_dict = {
            'bid': bid,
            'ask': ask,
            'side': side,
            'cash': state['cash'],
            'inventory': state['inventory'],
            'fair_value': fair_value
        }
        history.append(round_dict)

    pnl = mark_to_market_pnl(state['cash'], state['inventory'], true_value)

    return {
        'cash': state['cash'],
        'inventory': state['inventory'],
        'pnl': pnl,
        'fair_value': fair_value,
        'history': history
    }

# Step 14 - summarize_episode_pnls
import numpy as np

def summarize_episode_pnls(pnls):
    if len(pnls) == 0:
        return {
            'mean': 0,
            'std': 0,
            'worst': 0
        }

    mean = sum(pnls) / len(pnls)
    std = np.std(pnls)
    worst = min(pnls)

    return {
        'mean': mean,
        'std': std, 
        'worst': worst
    }

