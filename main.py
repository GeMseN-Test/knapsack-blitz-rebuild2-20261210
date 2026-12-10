import os
from bisect import bisect_right

_ONES = {}


def _swar_capacity(items, cap, total_value):
    """Exact DP over capacities packed into one big integer.

    Field j holds the best value using weight at most cap - j, so
    taking an item of weight w is a right shift by w fields plus its
    value in every field, and the answer ends in field 0.  Each field
    has one guard bit on top of the value bits, which makes an
    elementwise maximum possible with a handful of whole-integer
    operations.  Every field carries a constant offset larger than
    any single value, so candidate fields past the capacity (which
    hold only the item's value, no offset) always lose the maximum,
    and the packed integer never grows past cap + 1 fields.
    """
    width = total_value.bit_length() + 2
    key = (width, cap)
    cached = _ONES.get(key)
    if cached is None:
        ones = 1
        have = 1
        fields = cap + 1
        while have < fields:
            take = have if have < fields - have else fields - have
            ones |= ones << (width * take)
            have += take
        cached = (ones, ones << (width - 1))
        if len(_ONES) < 512:
            _ONES[key] = cached
    ones, guards = cached
    offset = 1 << (width - 2)
    dp = offset * ones
    for weight, value in items:
        cand = (dp >> (weight * width)) + value * ones
        # Guard bit of a field survives exactly where dp >= cand there.
        mask = ((dp | guards) - cand) & guards
        mask -= mask >> (width - 1)
        dp = cand ^ ((dp ^ cand) & mask)
    return (dp & ((1 << (width - 1)) - 1)) - offset


def _value_dp(items, cap, total_value):
    """Exact DP over values: min weight achieving each total value.

    Items go in lightest-value first so the reachable value range,
    and with it each list-comprehension step, grows as slowly as
    possible.  Weights above the capacity are capped at cap + 1,
    which keeps every entry a small integer.
    """
    big = cap + 1
    dp = [big] * (total_value + 1)
    dp[0] = 0
    reached = 0
    for weight, value in sorted(items, key=lambda item: item[1]):
        cand = [x + weight if x + weight <= cap else big for x in dp[:reached + 1]]
        reached += value
        dp[value:reached + 1] = list(map(min, dp[value:reached + 1], cand))
    answer = total_value
    while dp[answer] > cap:
        answer -= 1
    return answer


def _meet_in_middle(items, cap):
    """Split in half, enumerate subsets as packed weight/value ints.

    A subset is one integer, weight shifted above the value bits, so
    enumeration, sorting and the Pareto prune all run on plain ints.
    The right half is pruned to increasing weight and value, then a
    pointer walk pairs each left subset with the best right subset
    that still fits.
    """
    shift = sum(v for _, v in items).bit_length()
    value_mask = (1 << shift) - 1
    half = len(items) // 2

    def enumerate_subsets(part):
        codes = [0]
        for weight, value in part:
            code = (weight << shift) + value
            codes += [c + code for c in codes if (c >> shift) + weight <= cap]
        return codes

    left = enumerate_subsets(items[:half])
    right = enumerate_subsets(items[half:])
    right.sort()
    room_weights = []
    room_values = []
    best = -1
    for code in right:
        value = code & value_mask
        if value > best:
            best = value
            room_weights.append(code >> shift)
            room_values.append(value)
    left.sort(reverse=True)
    answer = 0
    idx = 0
    last = len(room_weights) - 1
    for code in left:
        room = cap - (code >> shift)
        while idx < last and room_weights[idx + 1] <= room:
            idx += 1
        total = (code & value_mask) + room_values[idx]
        if total > answer:
            answer = total
    return answer


def _branch_and_bound(items, cap, budget):
    """Ratio-ordered search with a fractional bound.

    Returns None when the node budget runs out, so the caller can fall
    back to a method with a guaranteed cost.  Only used for small n,
    where it usually finishes in a few hundred nodes.
    """
    ordered = sorted(items, key=lambda item: item[1] / item[0], reverse=True)
    weights = [item[0] for item in ordered]
    values = [item[1] for item in ordered]
    n = len(ordered)
    pref_w = [0] * (n + 1)
    pref_v = [0] * (n + 1)
    for i in range(n):
        pref_w[i + 1] = pref_w[i] + weights[i]
        pref_v[i + 1] = pref_v[i] + values[i]
    # Greedy fill in ratio order is the first incumbent.
    room = cap
    best = 0
    for i in range(n):
        if weights[i] <= room:
            room -= weights[i]
            best += values[i]
    nodes = [0]

    def search(i, room, value):
        nonlocal best
        nodes[0] += 1
        if nodes[0] > budget:
            return False
        if value > best:
            best = value
        if i == n:
            return True
        # Fractional fill of the remaining room bounds this branch.
        j = bisect_right(pref_w, pref_w[i] + room, i + 1, n + 1) - 1
        bound = value + (pref_v[j] - pref_v[i])
        if j < n:
            bound += (room - (pref_w[j] - pref_w[i])) * values[j] / weights[j]
        if bound <= best:
            return True
        if weights[i] <= room:
            if not search(i + 1, room - weights[i], value + values[i]):
                return False
        return search(i + 1, room, value)

    if search(0, cap, 0):
        return best
    return None


def _frontier(items, cap):
    """Pareto frontier fallback; exact for any case, used rarely."""
    front = [(0, 0)]
    for weight, value in items:
        shifted = [(w + weight, v + value) for w, v in front if w + weight <= cap]
        merged = []
        i = j = 0
        best = -1
        while i < len(front) or j < len(shifted):
            if j == len(shifted) or (i < len(front) and front[i][0] < shifted[j][0]):
                point = front[i]
                i += 1
            elif i == len(front) or shifted[j][0] < front[i][0]:
                point = shifted[j]
                j += 1
            else:
                point = front[i] if front[i][1] >= shifted[j][1] else shifted[j]
                i += 1
                j += 1
            if point[1] > best:
                best = point[1]
                merged.append(point)
        front = merged
    return front[-1][1]


def _prune_by_weight(items, cap):
    """Keep, per weight w, only the cap//w most valuable items.

    No solution takes more than cap//w items of weight w, and among
    those it would always pick the most valuable ones.
    """
    groups = {}
    for weight, value in items:
        bucket = groups.get(weight)
        if bucket is None:
            groups[weight] = [value]
        else:
            bucket.append(value)
    kept = []
    for weight, values in groups.items():
        limit = cap // weight
        if len(values) > limit:
            values.sort(reverse=True)
            del values[limit:]
        kept.extend((weight, value) for value in values)
    return kept


def _correlated(items):
    """True when value is almost a linear function of weight.

    Branch and bound prunes by value density; when every item has
    nearly the same density the fractional bound barely separates
    branches and the search explodes, so those cases go straight to
    a DP or meet in the middle instead of burning the node budget.
    """
    n = len(items)
    sum_w = sum_v = sum_ww = sum_vv = sum_wv = 0
    for weight, value in items:
        sum_w += weight
        sum_v += value
        sum_ww += weight * weight
        sum_vv += value * value
        sum_wv += weight * value
    cov = n * sum_wv - sum_w * sum_v
    var_w = n * sum_ww - sum_w * sum_w
    var_v = n * sum_vv - sum_v * sum_v
    if var_w <= 0 or var_v <= 0:
        return True
    return cov > 0 and cov * cov * 100 > 81 * var_w * var_v


def _core_solve(items, cap):
    """Fix items in or out by fractional-bound tests, solve the rest.

    Items are ordered by value density.  With a feasible incumbent of
    value best, an item whose exclusion bounds every solution at or
    below best must appear in any solution beating best, and an item
    whose forced inclusion bounds at or below best appears in none.
    If nothing beats best the incumbent itself is optimal, so the
    final answer is the max of best and the fixed-plus-core value.
    Bound comparisons are exact integer arithmetic, never floats.
    The remaining core is usually a handful of items.
    """
    ordered = sorted(items, key=lambda item: item[1] / item[0], reverse=True)
    weights = [item[0] for item in ordered]
    values = [item[1] for item in ordered]
    n = len(ordered)
    pref_w = [0] * (n + 1)
    pref_v = [0] * (n + 1)
    for i in range(n):
        pref_w[i + 1] = pref_w[i] + weights[i]
        pref_v[i + 1] = pref_v[i] + values[i]
    room = cap
    best = 0
    taken = [False] * n
    for i in range(n):
        if weights[i] <= room:
            room -= weights[i]
            best += values[i]
            taken[i] = True
    if values:
        single = max(values)
        if single > best:
            best = single

    def bound_at_most_best(exclude, forced_weight, forced_value):
        room = cap - forced_weight
        if room < 0:
            return True
        # Largest prefix fitting room once `exclude` is removed:
        # prefixes ending at or before it use pref_w directly, longer
        # prefixes get its weight back.
        j = bisect_right(pref_w, room) - 1
        if j > exclude:
            j = exclude
        longer = bisect_right(pref_w, room + weights[exclude]) - 1
        if longer > j and longer > exclude:
            j = longer
        used = pref_w[j] - (weights[exclude] if exclude < j else 0)
        whole = forced_value + pref_v[j] - (values[exclude] if exclude < j else 0)
        if whole > best:
            return False
        nxt = j if j != exclude else j + 1
        if nxt >= n:
            return True
        leftover = room - used
        return leftover * values[nxt] <= (best - whole) * weights[nxt]

    core = []
    fixed_weight = 0
    fixed_value = 0
    for i in range(n):
        if taken[i]:
            if bound_at_most_best(i, 0, 0):
                fixed_weight += weights[i]
                fixed_value += values[i]
            else:
                core.append(ordered[i])
        elif not bound_at_most_best(i, weights[i], values[i]):
            core.append(ordered[i])
    room = cap - fixed_weight
    if room < 0 or not core:
        return max(best, fixed_value) if room >= 0 else best
    core_value = sum(v for _, v in core)
    if room <= 20000 and len(core) * (room + 1) <= 400000:
        answer = _swar_capacity(core, room, core_value)
    elif len(core) <= 34:
        answer = None
        if not _correlated(core):
            answer = _branch_and_bound(core, room, 3000)
        if answer is None:
            answer = _meet_in_middle(core, room)
    elif core_value <= 3000:
        answer = _value_dp(core, room, core_value)
    elif room <= 100000:
        answer = _swar_capacity(core, room, core_value)
    else:
        answer = _frontier(core, room)
    return max(best, fixed_value + answer)


def solve_case(weights, values, cap):
    if cap == 0 or not weights:
        return 0
    if max(weights) <= cap and sum(weights) <= cap:
        return sum(values)
    items = [(w, v) for w, v in zip(weights, values) if w <= cap and v > 0]
    if not items:
        return 0
    total_value = sum(v for _, v in items)
    if sum(w for w, _ in items) <= cap:
        return total_value
    n = len(items)
    if n > 2000 and cap <= 10000:
        items = _prune_by_weight(items, cap)
        n = len(items)
        total_value = sum(v for _, v in items)
    if n <= 34:
        # Small n: packed DP when the capacity axis is tiny, core
        # reduction for the meet-in-the-middle sizes, else search
        # with meet in the middle behind it.
        if cap <= 20000 and n * (cap + 1) <= 400000:
            return _swar_capacity(items, cap, total_value)
        if n >= 20:
            return _core_solve(items, cap)
        if not _correlated(items):
            answer = _branch_and_bound(items, cap, 3000)
            if answer is not None:
                return answer
        return _meet_in_middle(items, cap)
    if cap <= 100000 or total_value <= 3000:
        return _core_solve(items, cap)
    if total_value <= 200000 and n * total_value <= 4000000:
        return _value_dp(items, cap, total_value)
    return _frontier(items, cap)


def main():
    in_dir = os.environ.get("INPUT_DIR", "/input")
    out_dir = os.environ.get("OUTPUT_DIR", "/output")
    name = os.listdir(in_dir)[0]
    with open(os.path.join(in_dir, name), "rb") as handle:
        nums = list(map(int, handle.read().split()))
    answers = []
    pos = 1
    for _ in range(nums[0]):
        count = nums[pos]
        cap = nums[pos + 1]
        start = pos + 2
        end = start + 2 * count
        answers.append(str(solve_case(nums[start:end:2], nums[start + 1:end:2], cap)))
        pos = end
    out_name = name[:-2] + "out" if name.endswith(".in") else name + ".out"
    fd = os.open(os.path.join(out_dir, out_name), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    os.write(fd, ("\n".join(answers) + "\n").encode())
    os.close(fd)
    os._exit(0)


main()
