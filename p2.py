import math
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

def cost_x_over_100(x): return x / 100.0
def cost_45(x): return 45.0
def cost_0(_x): return 0.0

def update_edge_flows(G, n_top, n_bot):
    for u, v in G.edges():
        G[u][v]["flow"] = 0

    G["S"]["A"]["flow"] += n_top
    G["A"]["E"]["flow"] += n_top

    G["S"]["B"]["flow"] += n_bot
    G["B"]["E"]["flow"] += n_bot

    return G

def update_edge_flows_b(G, n_top, n_bot, n_mid):
    for u, v in G.edges():
        G[u][v]["flow"] = 0.0

    G["S"]["A"]["flow"] += n_top
    G["A"]["E"]["flow"] += n_top

    G["S"]["B"]["flow"] += n_bot
    G["B"]["E"]["flow"] += n_bot

    G["S"]["A"]["flow"] += n_mid
    G["A"]["B"]["flow"] += n_mid
    G["B"]["E"]["flow"] += n_mid

def path_time(G, path):
    total = 0.0
    for u, v in zip(path, path[1:]):
        x = G[u][v]["flow"]
        total += G[u][v]["cost_fn"](x)
    return total

def main():
    #a
    N = 4000
    iters = 1000
    move_frac = 0.01
    G = nx.DiGraph()
    G.add_edge("S", "A", cost_fn=cost_x_over_100)
    G.add_edge("A", "E", cost_fn=cost_45)
    G.add_edge("S", "B", cost_fn=cost_45)
    G.add_edge("B", "E", cost_fn=cost_x_over_100)
    
    top_path = ["S", "A", "E"]
    bottom_path = ["S", "B", "E"]
    
    n_top = N
    n_bot = 0
    
    top_times, bot_times, overall_times = [], [], []
    
    for i in range(iters):
        G = update_edge_flows(G, n_top, n_bot)
        
        top_time = path_time(G, top_path)
        bot_time = path_time(G, bottom_path)
        
        top_times.append(top_time)
        bot_times.append(bot_time)
        overall_times.append((n_top * top_time + n_bot * bot_time) / N)
        
        if top_time < bot_time:
            move = min(move_frac * n_bot, n_bot)
            n_top += move
            n_bot -= move
        elif bot_time < top_time:
            move = min(move_frac * n_top, n_top)
            n_top -= move
            n_bot += move

    G = update_edge_flows(G, n_top, n_bot)
    T_top_final = path_time(G, top_path)
    T_bot_final = path_time(G, bottom_path)
    overall_final = (n_top * T_top_final + n_bot * T_bot_final) / N
    
    with PdfPages("braess_simulation.pdf") as pdf:
        plt.figure()
        plt.plot(top_times, label="Top path (S-A-E)")
        plt.plot(bot_times, label="Bottom path (S-B-E)")
        plt.plot(overall_times, label="Overall average")
        plt.xlabel("Iteration")
        plt.ylabel("Travel time")
        plt.title("Greedy Rerouting Dynamics (Braess Setup)")
        plt.legend()
        plt.tight_layout()
        pdf.savefig()
        plt.close()

        fig = plt.figure()
        plt.axis("off")

        text = (
            "Final Results\n\n"
            f"Top path drivers: {n_top}\n"
            f"Bottom path drivers: {n_bot}\n\n"
            f"Final T_top: {T_top_final:.4f}\n"
            f"Final T_bot: {T_bot_final:.4f}\n"
            f"Final Overall Average: {overall_final:.4f}\n\n"
        )

        plt.text(0.1, 0.8, text)
        pdf.savefig()
        plt.close()

    print("Saved output to braess_simulation.pdf")
    
    #b
    G = nx.DiGraph()
    G.add_edge("S", "A", cost_fn=cost_x_over_100)
    G.add_edge("A", "E", cost_fn=cost_45)
    G.add_edge("S", "B", cost_fn=cost_45)
    G.add_edge("B", "E", cost_fn=cost_x_over_100)
    G.add_edge("A", "B", cost_fn=cost_0)

    top_path = ["S", "A", "E"]
    bottom_path = ["S", "B", "E"]
    mid_path = ["S", "A", "B", "E"]
    
    n_top = 2010.051062999648
    n_bottom = 1989.9489370003516
    n_mid = 0.0
    
    top_times, bot_times, mid_times, overall_times = [], [], [], []
    
    for _ in range(iters):
        update_edge_flows_b(G, n_top, n_bottom, n_mid)

        T1 = path_time(G, top_path)
        T2 = path_time(G, bottom_path)
        T3 = path_time(G, mid_path)

        top_times.append(T1)
        bot_times.append(T2)
        mid_times.append(T3)
        overall_times.append((n_top*T1 + n_bottom*T2 + n_mid*T3) / N)

        times = [T1, T2, T3]
        counts = [n_top, n_bottom, n_mid]

        slow_t = max(times)
        fast_t = min(times)
        
        slow_idx = times.index(slow_t)
        fast_idx = times.index(fast_t)

        move = move_frac * counts[slow_idx]
        counts[slow_idx] -= move
        counts[fast_idx] += move

        n_top, n_bottom, n_mid = counts

    update_edge_flows_b(G, n_top, n_bottom, n_mid)
    T1f = path_time(G, top_path)
    T2f = path_time(G, bottom_path)
    T3f = path_time(G, mid_path)
    overall_final = (n_top*T1f + n_bottom*T2f + n_mid*T3f) / N
    
    with PdfPages("braess_simulation_b.pdf") as pdf:
        plt.figure()
        plt.plot(top_times, label="Top path (S-A-E)")
        plt.plot(bot_times, label="Bottom path (S-B-E)")
        plt.plot(mid_times, label="Middle path (S-A-B-E)")
        plt.plot(overall_times, label="Overall average")
        plt.xlabel("Iteration")
        plt.ylabel("Travel time")
        plt.title("Greedy Rerouting Dynamics (Braess Setup)")
        plt.legend()
        plt.tight_layout()
        pdf.savefig()
        plt.close()

        fig = plt.figure()
        plt.axis("off")

        text = (
            "Final Results\n\n"
            f"Top path drivers: {n_top}\n"
            f"Bottom path drivers: {n_bottom}\n\n"
            f"Middle path drivers: {n_mid}\n\n"
            f"Final T_top: {T1f:.4f}\n"
            f"Final T_bot: {T2f:.4f}\n"
            f"Final T_mid: {T3f:.4f}\n"
            f"Final Overall Average: {overall_final:.4f}\n\n"
        )

        plt.text(0.1, 0.8, text)
        pdf.savefig()
        plt.close()

    print("Saved output to braess_simulation_b.pdf")
    
if __name__ == "__main__":
    main()