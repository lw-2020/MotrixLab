"""Generate homework charts from the TensorBoard files produced by the demos."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "homework" / "hw4" / "images"
FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"

RUNS = {
    "CartPole": ROOT / "runs/cartpole/skrl/26-07-10_23-02-44-802094_PPO",
    "Pendulum (legacy total energy)": ROOT / "runs/pendulum/skrl/26-07-11_17-45-47-161943_PPO",
    "Pendulum (potential only)": ROOT / "runs/pendulum/skrl/26-07-11_17-57-26-019306_PPO",
    "Pendulum (phase-blended pilot)": ROOT / "runs/pendulum/skrl/26-07-22_00-06-46-511644_PPO",
    "Pendulum (phase-blended guarded)": ROOT / "runs/pendulum/skrl/26-07-22_00-18-28-431542_PPO",
    "Pendulum (Stage B physical kinetic)": ROOT / "runs/pendulum/skrl/26-07-22_23-00-31-048934_PPO",
    "Pendulum (Stage C gated velocity)": ROOT / "runs/pendulum/skrl/26-07-22_23-34-28-370669_PPO",
    "Pendulum (Stage D double energy)": ROOT / "runs/pendulum/skrl/26-07-22_23-49-53-628414_PPO",
    "Pendulum (Stage E kinetic 0.5)": ROOT / "runs/pendulum/skrl/26-07-22_23-58-09-434806_PPO",
    "Pendulum (Stage H ungated double energy)": ROOT / "runs/pendulum/skrl/26-07-23_00-24-21-056117_PPO",
    "Pendulum (Stage I sharpened upright)": ROOT / "runs/pendulum/skrl/26-07-23_00-31-03-720757_PPO",
    "Pendulum (Stage J2 linear energy)": ROOT / "runs/pendulum/skrl/26-07-23_00-45-49-838289_PPO",
    "Pendulum (Stage K2 combined sharpening)": ROOT / "runs/pendulum/skrl/26-07-23_00-50-02-056032_PPO",
    "Acrobot": ROOT / "runs/acrobot/skrl/26-07-10_23-05-10-770799_PPO",
}
EVALUATION_PATH = ROOT / "homework" / "hw4" / "pendulum_policy_evaluation.json"

COLORS = [(37, 99, 235), (22, 163, 74), (234, 88, 12), (147, 51, 234)]
INK = (15, 23, 42)
MUTED = (71, 85, 105)
GRID = (226, 232, 240)
WHITE = (255, 255, 255)


def font(size: int):
    return ImageFont.truetype(FONT_PATH, size=size)


def scalar_values(run_dir: Path, tag: str) -> tuple[np.ndarray, np.ndarray]:
    event_file = next(run_dir.glob("events.out.tfevents.*"))
    accumulator = EventAccumulator(str(event_file))
    accumulator.Reload()
    values = accumulator.Scalars(tag)
    return (
        np.asarray([value.step for value in values], dtype=float),
        np.asarray([value.value for value in values], dtype=float),
    )


def smooth(values: np.ndarray, window: int = 7) -> np.ndarray:
    if len(values) < window:
        return values
    kernel = np.ones(window, dtype=float) / window
    padding = window // 2
    padded = np.pad(values, (padding, padding), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def gaussian_tolerance(value: np.ndarray, target: float, margin: float) -> np.ndarray:
    distance = np.abs(value - target) / margin
    scale = np.sqrt(-2.0 * np.log(0.1))
    return np.exp(-0.5 * (distance * scale) ** 2)


def draw_axes(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], title: str, x_label: str, y_label: str):
    left, top, right, bottom = box
    draw.text((left, top - 38), title, fill=INK, font=font(24))
    for index in range(5):
        y = top + (bottom - top) * index / 4
        draw.line((left, y, right, y), fill=GRID, width=1)
    draw.line((left, top, left, bottom), fill=MUTED, width=2)
    draw.line((left, bottom, right, bottom), fill=MUTED, width=2)
    draw.text((left, bottom + 12), x_label, fill=MUTED, font=font(15))
    draw.text((left + 5, top + 5), y_label, fill=MUTED, font=font(15))


def plot_series(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    series: list[tuple[str, np.ndarray, np.ndarray, tuple[int, int, int]]],
):
    left, top, right, bottom = box
    cleaned_series = []
    for label, xs, ys, color in series:
        finite = np.isfinite(xs) & np.isfinite(ys)
        if np.any(finite):
            cleaned_series.append((label, xs[finite], ys[finite], color))
    if not cleaned_series:
        draw.text((left + 30, top + 30), "No finite values", fill=(185, 28, 28), font=font(18))
        return

    x_values = np.concatenate([x for _, x, _, _ in cleaned_series])
    y_values = np.concatenate([y for _, _, y, _ in cleaned_series])
    x_min, x_max = float(x_values.min()), float(x_values.max())
    y_min, y_max = float(y_values.min()), float(y_values.max())
    margin = max((y_max - y_min) * 0.12, 0.01)
    y_min -= margin
    y_max += margin

    def scale_x(value: float) -> float:
        return left + (value - x_min) / max(x_max - x_min, 1.0) * (right - left)

    def scale_y(value: float) -> float:
        return bottom - (value - y_min) / max(y_max - y_min, 1e-6) * (bottom - top)

    for index in range(5):
        y = top + (bottom - top) * index / 4
        value = y_max - (y_max - y_min) * index / 4
        draw.text((left - 62, y - 10), f"{value:.2f}", fill=MUTED, font=font(13))
    for index, (label, xs, ys, color) in enumerate(cleaned_series):
        points = [(scale_x(x), scale_y(y)) for x, y in zip(xs, smooth(ys))]
        if len(points) > 1:
            draw.line(points, fill=color, width=3)
        legend_top = top + 12 + 26 * index
        draw.rectangle((right - 255, legend_top, right - 243, legend_top + 12), fill=color)
        draw.text((right - 235, legend_top - 4), label, fill=INK, font=font(14))


def training_curves() -> None:
    image = Image.new("RGB", (1600, 1160), WHITE)
    draw = ImageDraw.Draw(image)
    draw.text((60, 38), "HW4: 三个基础控制任务训练曲线", fill=INK, font=font(34))
    configs = [
        ("CartPole", (80, 150, 1520, 410)),
        ("Pendulum", (80, 510, 1520, 770)),
        ("Acrobot", (80, 870, 1520, 1130)),
    ]
    source = {
        "CartPole": "CartPole",
        "Pendulum": "Pendulum (Stage K2 combined sharpening)",
        "Acrobot": "Acrobot",
    }
    for title, box in configs:
        draw_axes(draw, box, title, "Trainer timestep", "Mean instantaneous reward")
        xs, ys = scalar_values(RUNS[source[title]], "Reward / Instantaneous reward (mean)")
        plot_series(draw, box, [("mean reward (7-point MA)", xs, ys, COLORS[0])])
    image.save(OUTPUT_DIR / "three_demo_learning_curves.png")


def pendulum_comparison() -> None:
    image = Image.new("RGB", (1600, 760), WHITE)
    draw = ImageDraw.Draw(image)
    draw.text((60, 36), "Pendulum: 三种奖励设计的 Torch 训练曲线", fill=INK, font=font(34))
    box = (100, 150, 1520, 660)
    draw_axes(draw, box, "Mean instantaneous reward", "Trainer timestep", "Reward")
    series = []
    names = (
        "Pendulum (legacy total energy)",
        "Pendulum (potential only)",
        "Pendulum (phase-blended pilot)",
        "Pendulum (phase-blended guarded)",
    )
    labels = ("legacy total energy", "potential only", "phase blend", "phase blend + guard")
    for index, (name, label) in enumerate(zip(names, labels)):
        xs, ys = scalar_values(RUNS[name], "Reward / Instantaneous reward (mean)")
        series.append((label, xs, ys, COLORS[index]))
    plot_series(draw, box, series)
    image.save(OUTPUT_DIR / "pendulum_reward_comparison.png")


def pendulum_stage_b_training_comparison() -> None:
    image = Image.new("RGB", (1600, 1080), WHITE)
    draw = ImageDraw.Draw(image)
    draw.text((60, 36), "Pendulum Stage B: 单变量 Torch 训练对比", fill=INK, font=font(34))
    runs = (
        ("historical 0.5", RUNS["Pendulum (legacy total energy)"], COLORS[0]),
        ("physical 0.02559", RUNS["Pendulum (Stage B physical kinetic)"], COLORS[2]),
    )
    panels = (
        ((100, 150, 1520, 500), "Mean instantaneous reward", "Reward / Instantaneous reward (mean)"),
        ((100, 650, 1520, 1000), "Mean episode return", "Reward / Total reward (mean)"),
    )
    for box, title, tag in panels:
        draw_axes(draw, box, title, "Trainer timestep", "Reward")
        series = []
        for label, run, color in runs:
            xs, ys = scalar_values(run, tag)
            series.append((label, xs, ys, color))
        plot_series(draw, box, series)
    image.save(OUTPUT_DIR / "pendulum_stage_b_training_comparison.png")


def pendulum_stage_c_training_comparison() -> None:
    image = Image.new("RGB", (1600, 1080), WHITE)
    draw = ImageDraw.Draw(image)
    draw.text((60, 36), "Pendulum Stage C: 门控速度惩罚训练对比", fill=INK, font=font(34))
    runs = (
        ("historical 0.5", RUNS["Pendulum (legacy total energy)"], COLORS[0]),
        ("Stage B global cost", RUNS["Pendulum (Stage B physical kinetic)"], COLORS[2]),
        ("Stage C gated cost", RUNS["Pendulum (Stage C gated velocity)"], COLORS[1]),
    )
    panels = (
        ((100, 150, 1520, 500), "Mean instantaneous reward", "Reward / Instantaneous reward (mean)"),
        ((100, 650, 1520, 1000), "Mean episode return", "Reward / Total reward (mean)"),
    )
    for box, title, tag in panels:
        draw_axes(draw, box, title, "Trainer timestep", "Reward")
        series = []
        for label, run, color in runs:
            xs, ys = scalar_values(run, tag)
            series.append((label, xs, ys, color))
        plot_series(draw, box, series)
    image.save(OUTPUT_DIR / "pendulum_stage_c_training_comparison.png")


def pendulum_stage_d_training_comparison() -> None:
    image = Image.new("RGB", (1600, 1080), WHITE)
    draw = ImageDraw.Draw(image)
    draw.text((60, 36), "Pendulum Stage D: 能量权重 1x / 2x 归一化训练对比", fill=INK, font=font(34))
    runs = (
        ("Stage C energy 1x", RUNS["Pendulum (Stage C gated velocity)"], 4.0, COLORS[0]),
        ("Stage D energy 2x", RUNS["Pendulum (Stage D double energy)"], 5.0, COLORS[2]),
    )
    panels = (
        ((100, 150, 1520, 500), "Mean instantaneous reward / theoretical maximum", "Reward / Instantaneous reward (mean)"),
        ((100, 650, 1520, 1000), "Mean episode return / theoretical maximum", "Reward / Total reward (mean)"),
    )
    for box, title, tag in panels:
        draw_axes(draw, box, title, "Trainer timestep", "Normalized reward")
        series = []
        for label, run, per_step_max, color in runs:
            xs, ys = scalar_values(run, tag)
            denominator = per_step_max if "Instantaneous" in tag else 400.0 * per_step_max
            series.append((label, xs, ys / denominator, color))
        plot_series(draw, box, series)
    image.save(OUTPUT_DIR / "pendulum_stage_d_training_comparison.png")


def pendulum_stage_e_training_comparison() -> None:
    image = Image.new("RGB", (1600, 1080), WHITE)
    draw = ImageDraw.Draw(image)
    draw.text((60, 36), "Pendulum Stage E: 动能系数 0.02559 / 0.5 对比", fill=INK, font=font(34))
    runs = (
        ("Stage D coefficient 0.02559", RUNS["Pendulum (Stage D double energy)"], COLORS[0]),
        ("Stage E coefficient 0.5", RUNS["Pendulum (Stage E kinetic 0.5)"], COLORS[2]),
    )
    panels = (
        ((100, 150, 1520, 500), "Mean instantaneous reward / theoretical maximum", "Reward / Instantaneous reward (mean)"),
        ((100, 650, 1520, 1000), "Mean episode return / theoretical maximum", "Reward / Total reward (mean)"),
    )
    for box, title, tag in panels:
        draw_axes(draw, box, title, "Trainer timestep", "Normalized reward")
        series = []
        for label, run, color in runs:
            xs, ys = scalar_values(run, tag)
            denominator = 5.0 if "Instantaneous" in tag else 2000.0
            series.append((label, xs, ys / denominator, color))
        plot_series(draw, box, series)
    image.save(OUTPUT_DIR / "pendulum_stage_e_training_comparison.png")


def pendulum_stage_i_training_comparison() -> None:
    image = Image.new("RGB", (1600, 1080), WHITE)
    draw = ImageDraw.Draw(image)
    draw.text((60, 36), "Pendulum Stage I: upright / upright^4 对比", fill=INK, font=font(34))
    runs = (
        ("Stage H: 3 * upright", RUNS["Pendulum (Stage H ungated double energy)"], COLORS[0]),
        ("Stage I: 3 * upright^4", RUNS["Pendulum (Stage I sharpened upright)"], COLORS[2]),
    )
    panels = (
        ((100, 150, 1520, 500), "Mean instantaneous reward / theoretical maximum", "Reward / Instantaneous reward (mean)"),
        ((100, 650, 1520, 1000), "Mean episode return / theoretical maximum", "Reward / Total reward (mean)"),
    )
    for box, title, tag in panels:
        draw_axes(draw, box, title, "Trainer timestep", "Normalized reward")
        series = []
        for label, run, color in runs:
            xs, ys = scalar_values(run, tag)
            denominator = 5.0 if "Instantaneous" in tag else 2000.0
            series.append((label, xs, ys / denominator, color))
        plot_series(draw, box, series)
    image.save(OUTPUT_DIR / "pendulum_stage_i_training_comparison.png")


def pendulum_stage_k2_training_comparison() -> None:
    image = Image.new("RGB", (1600, 1080), WHITE)
    draw = ImageDraw.Draw(image)
    draw.text((60, 36), "Pendulum Stage K2: Gaussian / Linear 能量容差", fill=INK, font=font(34))
    runs = (
        ("Stage I: Gaussian energy", RUNS["Pendulum (Stage I sharpened upright)"], COLORS[0]),
        ("Stage K2: Linear energy", RUNS["Pendulum (Stage K2 combined sharpening)"], COLORS[2]),
    )
    panels = (
        ((100, 150, 1520, 500), "Mean instantaneous reward / theoretical maximum", "Reward / Instantaneous reward (mean)"),
        ((100, 650, 1520, 1000), "Mean episode return / theoretical maximum", "Reward / Total reward (mean)"),
    )
    for box, title, tag in panels:
        draw_axes(draw, box, title, "Trainer timestep", "Normalized reward")
        series = []
        for label, run, color in runs:
            xs, ys = scalar_values(run, tag)
            denominator = 5.0 if "Instantaneous" in tag else 2000.0
            series.append((label, xs, ys / denominator, color))
        plot_series(draw, box, series)
    image.save(OUTPUT_DIR / "pendulum_stage_k2_training_comparison.png")


def energy_shaping() -> None:
    image = Image.new("RGB", (1600, 1120), WHITE)
    draw = ImageDraw.Draw(image)
    draw.text((60, 36), "Pendulum: 总机械能摆起与顶点捕获", fill=INK, font=font(34))
    angle = np.linspace(-np.pi, np.pi, 400)
    inertia = 0.251
    gravitational_scale = 1.0 * 9.81 * 0.5
    target_energy = 2.0 * gravitational_scale
    potential_energy = gravitational_scale * (1.0 + np.cos(angle))
    target_speed = np.sqrt(np.maximum(2.0 * (target_energy - potential_energy) / inertia, 0.0))

    phase_box = (100, 150, 1520, 520)
    draw_axes(
        draw,
        phase_box,
        "E = E* 的相轨迹",
        "Angle q (rad), 0 = upright, ±pi = hanging down",
        "Angular velocity (rad/s)",
    )
    plot_series(
        draw,
        phase_box,
        [
            ("positive branch", angle, target_speed, COLORS[0]),
            ("negative branch", angle, -target_speed, COLORS[2]),
        ],
    )

    capture_gate = gaussian_tolerance(angle, target=0.0, margin=np.deg2rad(30.0))
    balance_on_manifold = gaussian_tolerance(target_speed, target=0.0, margin=2.0)
    upright = (1.0 + np.cos(angle)) * 0.5
    reward_on_manifold = 2.0 * upright + (1.0 - capture_gate) + 2.0 * capture_gate * balance_on_manifold
    normalized_rest_energy = potential_energy / target_energy
    rest_energy_score = gaussian_tolerance(normalized_rest_energy, target=1.0, margin=1.0)
    reward_at_rest = 2.0 * upright + (1.0 - capture_gate) * rest_energy_score + 2.0 * capture_gate

    reward_box = (100, 665, 1520, 1035)
    draw_axes(
        draw,
        reward_box,
        "分阶段奖励如何区分摆起轨迹与最终平衡点",
        "Angle q (rad)",
        "Reward (zero action)",
    )
    plot_series(
        draw,
        reward_box,
        [
            ("on target-energy manifold", angle, reward_on_manifold, COLORS[0]),
            ("at rest", angle, reward_at_rest, COLORS[1]),
        ],
    )
    draw.text(
        (115, 1065),
        "E = E* describes valid swing-up transients; the unique maximum is upright rest at (q, omega) = (0, 0).",
        fill=MUTED,
        font=font(16),
    )
    image.save(OUTPUT_DIR / "pendulum_energy_shaping.png")


def pendulum_training_diagnostics() -> None:
    image = Image.new("RGB", (1600, 1510), WHITE)
    draw = ImageDraw.Draw(image)
    draw.text((60, 36), "Pendulum 新版奖励：训练分量与物理状态诊断", fill=INK, font=font(34))
    run = RUNS["Pendulum (phase-blended guarded)"]
    panels = [
        (
            (90, 145, 1520, 425),
            "Reward components",
            "Component value",
            (
                ("upright", "Reward Instant / upright (mean)"),
                ("swing energy", "Reward Instant / swing_energy (mean)"),
                ("capture balance", "Reward Instant / capture_balance (mean)"),
                ("overshoot cost", "Reward Instant / energy_overshoot_cost (mean)"),
            ),
        ),
        (
            (90, 500, 1520, 780),
            "Mean absolute angle",
            "Radians",
            (("|q|", "metrics / absolute_angle (mean)"),),
        ),
        (
            (90, 855, 1520, 1135),
            "Mean absolute angular velocity",
            "rad/s",
            (("|omega|", "metrics / absolute_angular_velocity (mean)"),),
        ),
        (
            (90, 1210, 1520, 1490),
            "Normalized energy error and capture gate",
            "Metric value",
            (
                ("|E/E* - 1|", "metrics / absolute_energy_error (mean)"),
                ("energy overshoot", "metrics / energy_overshoot (mean)"),
            ),
        ),
    ]
    for box, title, y_label, tags in panels:
        draw_axes(draw, box, title, "Trainer timestep", y_label)
        series = []
        for index, (label, tag) in enumerate(tags):
            xs, ys = scalar_values(run, tag)
            series.append((label, xs, ys, COLORS[index]))
        plot_series(draw, box, series)
    image.save(OUTPUT_DIR / "pendulum_training_diagnostics.png")


def draw_bar_panel(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    title: str,
    labels: list[str],
    values: list[float],
    value_format: str,
    fixed_max: float | None = None,
) -> None:
    left, top, right, bottom = box
    draw.text((left, top - 38), title, fill=INK, font=font(22))
    y_max = fixed_max if fixed_max is not None else max(values) * 1.2
    y_max = max(y_max, 1e-6)
    for index in range(5):
        y = top + (bottom - top) * index / 4
        value = y_max * (1.0 - index / 4)
        draw.line((left, y, right, y), fill=GRID, width=1)
        draw.text((left - 58, y - 9), f"{value:.2f}", fill=MUTED, font=font(12))
    draw.line((left, top, left, bottom), fill=MUTED, width=2)
    draw.line((left, bottom, right, bottom), fill=MUTED, width=2)
    slot_width = (right - left) / len(values)
    bar_width = slot_width * 0.48
    for index, (label, value) in enumerate(zip(labels, values)):
        center = left + slot_width * (index + 0.5)
        bar_top = bottom - value / y_max * (bottom - top)
        draw.rectangle((center - bar_width / 2, bar_top, center + bar_width / 2, bottom), fill=COLORS[index])
        value_text = value_format.format(value)
        text_box = draw.textbbox((0, 0), value_text, font=font(15))
        value_y = bar_top - 26
        value_fill = INK
        if value_y < top + 6:
            value_y = bar_top + 8
            value_fill = WHITE
        draw.text(
            (center - (text_box[2] - text_box[0]) / 2, value_y),
            value_text,
            fill=value_fill,
            font=font(15),
        )
        label_box = draw.textbbox((0, 0), label, font=font(13))
        draw.text((center - (label_box[2] - label_box[0]) / 2, bottom + 10), label, fill=MUTED, font=font(13))


def pendulum_policy_evaluation() -> None:
    evaluation = json.loads(EVALUATION_PATH.read_text(encoding="utf-8"))
    policies = evaluation["policies"]
    keys = (
        "original_total_energy",
        "potential_only",
        "phase_blended_pilot",
        "phase_blended_guarded",
    )
    labels = ["legacy", "potential", "blend", "blend + guard"]

    image = Image.new("RGB", (1600, 1030), WHITE)
    draw = ImageDraw.Draw(image)
    draw.text((60, 36), "Pendulum: 同初始状态的确定性策略评估", fill=INK, font=font(34))
    panels = [
        (
            (100, 165, 755, 445),
            "Stable upright occupancy (%)",
            [100.0 * policies[key]["stable_upright_fraction"] for key in keys],
            "{:.2f}%",
            100.0,
        ),
        (
            (890, 165, 1545, 445),
            "Environment success rate (%)",
            [100.0 * policies[key]["env_success_rate_80_percent_stable"] for key in keys],
            "{:.2f}%",
            100.0,
        ),
        (
            (100, 650, 755, 930),
            "Mean absolute angle (deg)",
            [np.rad2deg(policies[key]["mean_abs_angle_rad"]) for key in keys],
            "{:.2f}",
            None,
        ),
        (
            (890, 650, 1545, 930),
            "Mean absolute angular velocity (rad/s)",
            [policies[key]["mean_abs_angular_velocity_rad_s"] for key in keys],
            "{:.4f}",
            None,
        ),
    ]
    for box, title, values, value_format, fixed_max in panels:
        draw_bar_panel(draw, box, title, labels, values, value_format, fixed_max)
    image.save(OUTPUT_DIR / "pendulum_policy_evaluation.png")


def pendulum_stage_b_policy_evaluation() -> None:
    evaluation = json.loads(EVALUATION_PATH.read_text(encoding="utf-8"))
    policies = evaluation["policies"]
    keys = ("original_total_energy", "stage_b_physical_kinetic")
    labels = ["historical 0.5", "physical 0.02559"]

    image = Image.new("RGB", (1600, 1030), WHITE)
    draw = ImageDraw.Draw(image)
    draw.text((60, 36), "Pendulum Stage B: 固定 256 初始状态评估", fill=INK, font=font(34))
    panels = [
        (
            (100, 165, 755, 445),
            "Environment success rate (%)",
            [100.0 * policies[key]["env_success_rate_80_percent_stable"] for key in keys],
            "{:.2f}%",
            100.0,
        ),
        (
            (890, 165, 1545, 445),
            "P95 absolute angle (deg)",
            [np.rad2deg(policies[key]["p95_abs_angle_rad"]) for key in keys],
            "{:.2f}",
            None,
        ),
        (
            (100, 650, 755, 930),
            "Mean capture time, capped (s)",
            [policies[key]["mean_capture_time_s_capped"] for key in keys],
            "{:.2f}",
            10.0,
        ),
        (
            (890, 650, 1545, 930),
            "Maximum angular velocity (rad/s)",
            [policies[key]["max_abs_angular_velocity_rad_s"] for key in keys],
            "{:.2f}",
            None,
        ),
    ]
    for box, title, values, value_format, fixed_max in panels:
        draw_bar_panel(draw, box, title, labels, values, value_format, fixed_max)
    image.save(OUTPUT_DIR / "pendulum_stage_b_policy_evaluation.png")


def pendulum_stage_c_policy_evaluation() -> None:
    evaluation = json.loads(EVALUATION_PATH.read_text(encoding="utf-8"))
    policies = evaluation["policies"]
    keys = (
        "original_total_energy",
        "stage_b_physical_kinetic",
        "stage_c_gated_velocity_best",
        "stage_c_gated_velocity",
    )
    labels = ["historical", "Stage B final", "Stage C best", "Stage C final"]

    image = Image.new("RGB", (1600, 1030), WHITE)
    draw = ImageDraw.Draw(image)
    draw.text((60, 36), "Pendulum Stage C: 固定 256 初始状态评估", fill=INK, font=font(34))
    panels = [
        (
            (100, 165, 755, 445),
            "Environment success rate (%)",
            [100.0 * policies[key]["env_success_rate_80_percent_stable"] for key in keys],
            "{:.2f}%",
            100.0,
        ),
        (
            (890, 165, 1545, 445),
            "P95 absolute angle (deg)",
            [np.rad2deg(policies[key]["p95_abs_angle_rad"]) for key in keys],
            "{:.2f}",
            None,
        ),
        (
            (100, 650, 755, 930),
            "Mean capture time, capped (s)",
            [policies[key]["mean_capture_time_s_capped"] for key in keys],
            "{:.2f}",
            10.0,
        ),
        (
            (890, 650, 1545, 930),
            "Maximum angular velocity (rad/s)",
            [policies[key]["max_abs_angular_velocity_rad_s"] for key in keys],
            "{:.2f}",
            None,
        ),
    ]
    for box, title, values, value_format, fixed_max in panels:
        draw_bar_panel(draw, box, title, labels, values, value_format, fixed_max)
    image.save(OUTPUT_DIR / "pendulum_stage_c_policy_evaluation.png")


def pendulum_stage_d_policy_evaluation() -> None:
    evaluation = json.loads(EVALUATION_PATH.read_text(encoding="utf-8"))
    policies = evaluation["policies"]
    keys = (
        "stage_c_gated_velocity_best",
        "stage_c_gated_velocity",
        "stage_d_double_energy_reward_best",
        "stage_d_double_energy_reward",
    )
    labels = ["Stage C best", "Stage C final", "Stage D best", "Stage D final"]

    image = Image.new("RGB", (1600, 1030), WHITE)
    draw = ImageDraw.Draw(image)
    draw.text((60, 36), "Pendulum Stage D: 固定 256 初始状态评估", fill=INK, font=font(34))
    panels = [
        (
            (100, 165, 755, 445),
            "Environment success rate (%)",
            [100.0 * policies[key]["env_success_rate_80_percent_stable"] for key in keys],
            "{:.2f}%",
            100.0,
        ),
        (
            (890, 165, 1545, 445),
            "P95 absolute angle (deg)",
            [np.rad2deg(policies[key]["p95_abs_angle_rad"]) for key in keys],
            "{:.2f}",
            None,
        ),
        (
            (100, 650, 755, 930),
            "Mean capture time, capped (s)",
            [policies[key]["mean_capture_time_s_capped"] for key in keys],
            "{:.2f}",
            10.0,
        ),
        (
            (890, 650, 1545, 930),
            "Maximum angular velocity (rad/s)",
            [policies[key]["max_abs_angular_velocity_rad_s"] for key in keys],
            "{:.2f}",
            None,
        ),
    ]
    for box, title, values, value_format, fixed_max in panels:
        draw_bar_panel(draw, box, title, labels, values, value_format, fixed_max)
    image.save(OUTPUT_DIR / "pendulum_stage_d_policy_evaluation.png")


def pendulum_stage_e_policy_evaluation() -> None:
    evaluation = json.loads(EVALUATION_PATH.read_text(encoding="utf-8"))
    policies = evaluation["policies"]
    keys = (
        "stage_d_double_energy_reward_best",
        "stage_d_double_energy_reward",
        "stage_e_kinetic_0_5_best",
        "stage_e_kinetic_0_5",
    )
    labels = ["Stage D best", "Stage D final", "Stage E best", "Stage E final"]

    image = Image.new("RGB", (1600, 1030), WHITE)
    draw = ImageDraw.Draw(image)
    draw.text((60, 36), "Pendulum Stage E: 固定 256 初始状态评估", fill=INK, font=font(34))
    panels = [
        (
            (100, 165, 755, 445),
            "Environment success rate (%)",
            [100.0 * policies[key]["env_success_rate_80_percent_stable"] for key in keys],
            "{:.2f}%",
            100.0,
        ),
        (
            (890, 165, 1545, 445),
            "P95 absolute angle (deg)",
            [np.rad2deg(policies[key]["p95_abs_angle_rad"]) for key in keys],
            "{:.2f}",
            None,
        ),
        (
            (100, 650, 755, 930),
            "Mean capture time, capped (s)",
            [policies[key]["mean_capture_time_s_capped"] for key in keys],
            "{:.2f}",
            10.0,
        ),
        (
            (890, 650, 1545, 930),
            "Maximum angular velocity (rad/s)",
            [policies[key]["max_abs_angular_velocity_rad_s"] for key in keys],
            "{:.2f}",
            None,
        ),
    ]
    for box, title, values, value_format, fixed_max in panels:
        draw_bar_panel(draw, box, title, labels, values, value_format, fixed_max)
    image.save(OUTPUT_DIR / "pendulum_stage_e_policy_evaluation.png")


def pendulum_stage_i_policy_evaluation() -> None:
    evaluation = json.loads(EVALUATION_PATH.read_text(encoding="utf-8"))
    policies = evaluation["policies"]
    keys = (
        "stage_h_ungated_double_energy_best",
        "stage_h_ungated_double_energy",
        "stage_i_sharpened_upright_best",
        "stage_i_sharpened_upright",
    )
    labels = ["Stage H best", "Stage H final", "Stage I best", "Stage I final"]

    image = Image.new("RGB", (1600, 1030), WHITE)
    draw = ImageDraw.Draw(image)
    draw.text((60, 36), "Pendulum Stage I: 固定 256 初始状态评估", fill=INK, font=font(34))
    panels = [
        (
            (100, 165, 755, 445),
            "Environment success rate (%)",
            [100.0 * policies[key]["env_success_rate_80_percent_stable"] for key in keys],
            "{:.2f}%",
            100.0,
        ),
        (
            (890, 165, 1545, 445),
            "P95 absolute angle (deg)",
            [np.rad2deg(policies[key]["p95_abs_angle_rad"]) for key in keys],
            "{:.2f}",
            None,
        ),
        (
            (100, 650, 755, 930),
            "Mean capture time, capped (s)",
            [policies[key]["mean_capture_time_s_capped"] for key in keys],
            "{:.2f}",
            10.0,
        ),
        (
            (890, 650, 1545, 930),
            "Maximum angular velocity (rad/s)",
            [policies[key]["max_abs_angular_velocity_rad_s"] for key in keys],
            "{:.2f}",
            None,
        ),
    ]
    for box, title, values, value_format, fixed_max in panels:
        draw_bar_panel(draw, box, title, labels, values, value_format, fixed_max)
    image.save(OUTPUT_DIR / "pendulum_stage_i_policy_evaluation.png")


def pendulum_stage_k2_policy_evaluation() -> None:
    evaluation = json.loads(EVALUATION_PATH.read_text(encoding="utf-8"))
    policies = evaluation["policies"]
    keys = (
        "stage_i_sharpened_upright_best",
        "stage_i_sharpened_upright",
        "stage_k2_combined_sharpening_best",
        "stage_k2_combined_sharpening",
    )
    labels = ["Stage I best", "Stage I final", "Stage K2 best", "Stage K2 final"]

    image = Image.new("RGB", (1600, 1030), WHITE)
    draw = ImageDraw.Draw(image)
    draw.text((60, 36), "Pendulum Stage K2: 固定 256 初始状态评估", fill=INK, font=font(34))
    panels = [
        (
            (100, 165, 755, 445),
            "Environment success rate (%)",
            [100.0 * policies[key]["env_success_rate_80_percent_stable"] for key in keys],
            "{:.2f}%",
            100.0,
        ),
        (
            (890, 165, 1545, 445),
            "P95 absolute angle (deg)",
            [np.rad2deg(policies[key]["p95_abs_angle_rad"]) for key in keys],
            "{:.2f}",
            None,
        ),
        (
            (100, 650, 755, 930),
            "Mean capture time, capped (s)",
            [policies[key]["mean_capture_time_s_capped"] for key in keys],
            "{:.2f}",
            10.0,
        ),
        (
            (890, 650, 1545, 930),
            "Maximum angular velocity (rad/s)",
            [policies[key]["max_abs_angular_velocity_rad_s"] for key in keys],
            "{:.2f}",
            None,
        ),
    ]
    for box, title, values, value_format, fixed_max in panels:
        draw_bar_panel(draw, box, title, labels, values, value_format, fixed_max)
    image.save(OUTPUT_DIR / "pendulum_stage_k2_policy_evaluation.png")


def write_metrics() -> None:
    summary = {}
    for name, run_dir in RUNS.items():
        reward_steps, rewards = scalar_values(run_dir, "Reward / Instantaneous reward (mean)")
        finite_rewards = rewards[np.isfinite(rewards)]
        first_nonfinite = np.flatnonzero(~np.isfinite(rewards))
        entry = {
            "trainer_timesteps": int(reward_steps[-1]),
            "instantaneous_reward_initial": float(rewards[0]),
            "instantaneous_reward_final": float(finite_rewards[-1]) if len(finite_rewards) else None,
            "instantaneous_reward_peak": float(np.max(finite_rewards)) if len(finite_rewards) else None,
            "first_nonfinite_reward_timestep": int(reward_steps[first_nonfinite[0]]) if len(first_nonfinite) else None,
        }
        for source_tag, target_key in (
            ("Reward / Total reward (mean)", "episode_return_final"),
            ("Episode / Total timesteps (mean)", "episode_length_final"),
        ):
            try:
                _, values = scalar_values(run_dir, source_tag)
                finite_values = values[np.isfinite(values)]
                entry[target_key] = float(finite_values[-1]) if len(finite_values) else None
            except KeyError:
                entry[target_key] = None
        for source_tag, target_key in (
            ("metrics / absolute_angle (mean)", "absolute_angle_final"),
            ("metrics / absolute_angular_velocity (mean)", "absolute_angular_velocity_final"),
            ("metrics / absolute_energy_error (mean)", "absolute_normalized_energy_error_final"),
        ):
            try:
                _, values = scalar_values(run_dir, source_tag)
                finite_values = values[np.isfinite(values)]
                entry[target_key] = float(finite_values[-1]) if len(finite_values) else None
            except KeyError:
                entry[target_key] = None
        summary[name] = entry
    (ROOT / "homework" / "hw4" / "metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    training_curves()
    pendulum_comparison()
    pendulum_stage_b_training_comparison()
    pendulum_stage_c_training_comparison()
    pendulum_stage_d_training_comparison()
    pendulum_stage_e_training_comparison()
    pendulum_stage_i_training_comparison()
    pendulum_stage_k2_training_comparison()
    energy_shaping()
    pendulum_training_diagnostics()
    pendulum_policy_evaluation()
    pendulum_stage_b_policy_evaluation()
    pendulum_stage_c_policy_evaluation()
    pendulum_stage_d_policy_evaluation()
    pendulum_stage_e_policy_evaluation()
    pendulum_stage_i_policy_evaluation()
    pendulum_stage_k2_policy_evaluation()
    write_metrics()


if __name__ == "__main__":
    main()
