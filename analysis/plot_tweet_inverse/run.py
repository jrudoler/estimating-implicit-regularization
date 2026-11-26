"""Render the site's scalar inverse problem as a standalone social GIF."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def render(output):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 16})
    red, blue, ink, gray = "#de504b", "#367fb7", "#202a35", "#626970"
    fig = plt.figure(figsize=(12, 9), dpi=100, facecolor="white")
    ax = fig.add_axes([.09, .34, .85, .55])
    x = np.linspace(-.25, 2.5, 400)
    loss = .5 * (x - 2) ** 2
    ax.set(xlim=(-.25, 2.5), ylim=(-.06, 3.1))
    ax.set_xlabel(r"$\theta$", fontsize=17, labelpad=9)
    ax.set_ylabel("Objective function", fontsize=20, labelpad=18, color=ink)
    ax.set_xticks([.8], [r"$\hat\theta$"])
    ax.set_yticks([])
    ax.tick_params(colors=gray, labelsize=14, length=0, pad=8)
    ax.spines[["top", "right"]].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color("#d2d7dc")
    ax.grid(axis="y", color="#edf0f2", lw=1)
    ax.plot(x, loss, color=red, lw=3, label="Empirical loss")
    penalty, = ax.plot(x, x * 0, color=blue, lw=3, ls="--", label="Regularization")
    total, = ax.plot(x, loss, color=gray, lw=4, label="Total")
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.04), ncol=3,
              frameon=False, fontsize=19, handlelength=1.8, columnspacing=1.8)
    ax.axvline(.8, color=ink, lw=1.7, ls=(0, (3, 3)))
    ax.text(.8, 3.03, "Learned weights", ha="center", va="top",
            color=ink, fontsize=16, bbox=dict(facecolor="white", edgecolor="none", pad=4))
    point, = ax.plot([], [], "D", color=gray, ms=10, markeredgecolor="white", zorder=6)
    minimum_label = ax.text(0, 0, "", fontsize=15, color=ink)
    # Strength and gradients share fixed scales throughout the animation.
    strength = fig.add_axes([.10, .075, .30, .14])
    strength.set(xlim=(0, 1), ylim=(0, 1))
    strength.axis("off")
    strength.text(0, .95, "Regularization strength", fontsize=18, color=ink)
    strength.plot([0, 1], [.48, .48], color="#e6ebef", lw=14, solid_capstyle="round")
    bar, = strength.plot([0, .15], [.48, .48], color=blue, lw=14, solid_capstyle="round")
    lambda_label = strength.text(0, -.02, "", fontsize=19, color=blue)
    strength.text(1, -.02, "1", ha="right", fontsize=14, color=gray)
    gradients = fig.add_axes([.51, .065, .43, .155])
    gradients.set(xlim=(-1.45, 1.45), ylim=(-.65, .85))
    gradients.axis("off")
    gradients.text(0, .78, r"Gradients at $\hat\theta$", ha="center", fontsize=18, color=ink)
    gradients.plot([0, 0], [-.10, .35], color="#d2d7dc", lw=1)
    gradients.annotate("", xy=(-1.2, .12), xytext=(0, .12),
                       arrowprops=dict(arrowstyle="-|>", color=red, lw=4, mutation_scale=22))
    gradient_arrow = gradients.annotate("", xy=(.24, .12), xytext=(0, .12),
                       arrowprops=dict(arrowstyle="-|>", color=blue, lw=4, mutation_scale=22))
    gradients.text(-.72, .37, r"$\nabla L$", ha="center", color=red, fontsize=20)
    gradients.text(.72, .37, r"$\nabla R$", ha="center", color=blue, fontsize=20)
    net_label = gradients.text(0, -.50, "", ha="center", fontsize=18, color=gray)
    frames = []
    # Hold, fit, then hold the solution. Restart rather than reverse the fit.
    for i in range(100):
        u = np.clip((i - 15) / 50, 0, 1)
        ease = u * u * (3 - 2 * u)
        lam = .15 + .60 * ease
        optimum = 2 / (1 + 2 * lam)
        assert abs((.8 - 2) + 2 * .75 * .8) < 1e-12
        penalty.set_ydata(lam * x**2)
        total.set_ydata(loss + lam * x**2)
        val = .5 * (optimum - 2)**2 + lam * optimum**2
        point.set_data([optimum], [val])
        minimum_label.set_position((optimum + .10, val + .25))
        minimum_label.set_text("Minimum")
        bar.set_xdata([0, lam])
        lambda_label.set_text(rf"$\lambda = {lam:.2f}$")
        gradient_arrow.xy = (2 * lam * .8, .12)
        net = -1.2 + 2 * lam * .8
        net_label.set_text(rf"$\nabla L + \nabla R = {net:.2f}$" if u < 1 else
                           r"$\nabla L + \nabla R = 0$")
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()))
    # One shared palette keeps colors stable throughout the loop.
    palette = frames[-1].quantize(colors=128)
    frames = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
    output.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(output, save_all=True, append_images=frames[1:], duration=80,
                   loop=0, optimize=True, disposal=1)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    render(parser.parse_args().output)
