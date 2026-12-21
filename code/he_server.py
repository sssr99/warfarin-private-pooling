"""Server circuit of the paper (variant B, 6 levels): the encrypted gradient each step computes."""
c2 = 0.04
def server_grad_B6(ex_, ey, EW, Ev):
    Dd = len(ex_); H = len(Ev); u = []
    for k in range(H):
        a = None
        for j in range(Dd):
            t = ex_[j] * EW[j][k]; a = t if a is None else a + t
        u.append(a)
    # derivative term first, while u_k and v_k are still at their original levels
    g = [(u[k] * Ev[k]) * (2 * c2) + Ev[k] for k in range(H)]
    Hk = [uk + (uk * uk) * c2 for uk in u]; yh = None
    for k in range(H):
        t = Hk[k] * Ev[k]; yh = t if yh is None else yh + t
    e = yh - ey; gv = [(e * Hk[k]).sum() for k in range(H)]; gW = [[None] * H for _ in range(Dd)]
    for k in range(H):
        du = e * g[k]
        for j in range(Dd): gW[j][k] = (ex_[j] * du).sum()
    return gW, gv
