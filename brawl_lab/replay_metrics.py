"""Per-game measures shared by the live scorer and retrospective replay analysis."""


def stock_outcome(policy_out, opponent_out, stocks_taken, stocks_lost):
    if policy_out != opponent_out:
        return "loss" if policy_out else "win"
    if stocks_taken == stocks_lost:
        return "draw"
    return "win" if stocks_taken > stocks_lost else "loss"


def fight_metrics(outcome, stocks_taken, stocks_lost, damage_dealt, damage_taken):
    margin = stocks_taken - stocks_lost
    return {
        "clean_win": int(outcome == "win" and stocks_lost == 0),
        "close_game": int(abs(margin) <= 1),
        "stock_margin": margin,
        "net_damage": damage_dealt - damage_taken,
    }
