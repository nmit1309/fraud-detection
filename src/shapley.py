"""Shapley chính xác, kiểm thử trên hàm giả (chưa dùng dữ liệu thật)."""
from itertools import combinations
from math import factorial, isclose

def shapley(players, v):
    """players: danh sách tên; v: hàm nhận frozenset, trả về giá trị liên minh."""
    n = len(players)
    # tính mỗi liên minh đúng một lần (5 ngân hàng = 32 tập con)
    value = {frozenset(c): v(frozenset(c))
             for k in range(n + 1) for c in combinations(players, k)}
    phi = {}
    for i in players:
        others = [p for p in players if p != i]
        phi[i] = sum(
            factorial(k) * factorial(n - k - 1) / factorial(n)
            * (value[frozenset(c) | {i}] - value[frozenset(c)])
            for k in range(n) for c in combinations(others, k))
    return phi

# Hàm giả: A và B đóng góp như nhau, E không đóng góp gì
SIZE = {"A": 3, "B": 3, "C": 2, "D": 1, "E": 0}

def v_gia(S):
    return sum(SIZE[p] for p in S) ** 0.5

if __name__ == "__main__":
    banks = list(SIZE)
    phi = shapley(banks, v_gia)
    for b, x in phi.items():
        print(b, round(x, 4))

    # 1. Tổng phần chia = giá trị của cả liên minh
    assert isclose(sum(phi.values()), v_gia(frozenset(banks)) - v_gia(frozenset()))
    # 2. Hai người giống nhau nhận như nhau
    assert isclose(phi["A"], phi["B"])
    # 3. Người không đóng góp nhận 0
    assert isclose(phi["E"], 0, abs_tol=1e-12)
    # 4. Trò chơi cộng tính: ai góp bao nhiêu nhận bấy nhiêu
    add = shapley(banks, lambda S: sum(SIZE[p] for p in S))
    assert all(isclose(add[b], SIZE[b], abs_tol=1e-12) for b in banks)
    print("Cả 4 kiểm thử đều đạt")
