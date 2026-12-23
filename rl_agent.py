"""Tác tử Học tăng cường mô phỏng (Tabular Q-Learning 27 trạng thái & Quỹ đạo 6 tháng)."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import config

RISK_TIERS: tuple[str, ...] = ("LOW", "MODERATE", "HIGH")
ADHERENCE_LEVELS: tuple[str, ...] = ("GOOD", "AVERAGE", "POOR")
CLINICAL_BURDENS: tuple[str, ...] = ("YOUNG_SIMPLE", "MIDDLE_RISK", "SENIOR_COMPLEX")

STATES: list[str] = [
    f"{risk}|{adherence}|{burden}"
    for risk in RISK_TIERS
    for adherence in ADHERENCE_LEVELS
    for burden in CLINICAL_BURDENS
]

ACTIONS: dict[str, dict[str, str]] = {
    "ROUTINE_EDUCATION_3M": {
        "label": "Nhắc tái khám định kỳ 3–6 tháng + giáo dục phòng ngừa",
        "description": (
            "Gửi nhắc lịch kiểm tra đường huyết/HbA1c mỗi 3–6 tháng cùng tài liệu "
            "dinh dưỡng và vận động duy trì lối sống lành mạnh."
        ),
    },
    "LIFESTYLE_COACHING_1M": {
        "label": "Nhắc tái khám sau 1 tháng + hướng dẫn dinh dưỡng & vận động 150 phút/tuần",
        "description": (
            "Đặt lịch nhắc sau 4 tuần kèm mục tiêu thực tế giảm 5–7% cân nặng (nếu thừa cân) "
            "và duy trì vận động thể lực tối thiểu 150 phút/tuần."
        ),
    },
    "BIWEEKLY_CHECKIN_GLUCOSE": {
        "label": "Nhắc tự theo dõi đường huyết & huyết áp 2 tuần/lần",
        "description": (
            "Nhắc người dùng ghi nhận nhật ký đường huyết, cân nặng và huyết áp mỗi 2 tuần "
            "để chuẩn bị dữ liệu đầy đủ cho lần tái khám kế tiếp."
        ),
    },
    "WEEKLY_ADHERENCE_NUDGE": {
        "label": "Nhắc tuân thủ hàng tuần + giáo dục tự quản lý DSMES từng bước",
        "description": (
            "Gửi nhắc nhở nhẹ hàng tuần kết hợp bài học ngắn về tự quản lý bệnh (DSMES) "
            "nhằm khắc phục rào cản quên lịch và cải thiện mức độ tuân thủ."
        ),
    },
    "PRIORITY_SPECIALIST_REMINDER": {
        "label": "Nhắc ưu tiên đặt lịch khám chuyên khoa Nội tiết trong 7 ngày",
        "description": (
            "Phát nhắc lịch mức ưu tiên yêu cầu đặt hẹn khám bác sĩ chuyên khoa trong 7 ngày "
            "tới cùng hướng dẫn nhận biết sớm dấu hiệu cảnh báo đường huyết tăng cao."
        ),
    },
}

ACTION_IDS: list[str] = list(ACTIONS.keys())

# Bảng phần thưởng nền theo (RiskTier, Adherence)
_BASE_REWARD_TABLE: dict[str, dict[str, float]] = {
    "LOW|GOOD": {
        "ROUTINE_EDUCATION_3M": 9.5,
        "LIFESTYLE_COACHING_1M": 6.0,
        "BIWEEKLY_CHECKIN_GLUCOSE": 3.0,
        "WEEKLY_ADHERENCE_NUDGE": 1.0,
        "PRIORITY_SPECIALIST_REMINDER": -3.0,
    },
    "LOW|AVERAGE": {
        "ROUTINE_EDUCATION_3M": 6.5,
        "LIFESTYLE_COACHING_1M": 9.0,
        "BIWEEKLY_CHECKIN_GLUCOSE": 5.5,
        "WEEKLY_ADHERENCE_NUDGE": 4.5,
        "PRIORITY_SPECIALIST_REMINDER": -1.5,
    },
    "LOW|POOR": {
        "ROUTINE_EDUCATION_3M": 2.0,
        "LIFESTYLE_COACHING_1M": 6.5,
        "BIWEEKLY_CHECKIN_GLUCOSE": 5.0,
        "WEEKLY_ADHERENCE_NUDGE": 9.0,
        "PRIORITY_SPECIALIST_REMINDER": 1.0,
    },
    "MODERATE|GOOD": {
        "ROUTINE_EDUCATION_3M": 4.0,
        "LIFESTYLE_COACHING_1M": 9.5,
        "BIWEEKLY_CHECKIN_GLUCOSE": 7.5,
        "WEEKLY_ADHERENCE_NUDGE": 5.0,
        "PRIORITY_SPECIALIST_REMINDER": 3.5,
    },
    "MODERATE|AVERAGE": {
        "ROUTINE_EDUCATION_3M": 2.0,
        "LIFESTYLE_COACHING_1M": 7.0,
        "BIWEEKLY_CHECKIN_GLUCOSE": 9.5,
        "WEEKLY_ADHERENCE_NUDGE": 8.0,
        "PRIORITY_SPECIALIST_REMINDER": 5.0,
    },
    "MODERATE|POOR": {
        "ROUTINE_EDUCATION_3M": -2.0,
        "LIFESTYLE_COACHING_1M": 5.0,
        "BIWEEKLY_CHECKIN_GLUCOSE": 7.0,
        "WEEKLY_ADHERENCE_NUDGE": 10.0,
        "PRIORITY_SPECIALIST_REMINDER": 6.5,
    },
    "HIGH|GOOD": {
        "ROUTINE_EDUCATION_3M": -4.0,
        "LIFESTYLE_COACHING_1M": 4.0,
        "BIWEEKLY_CHECKIN_GLUCOSE": 9.0,
        "WEEKLY_ADHERENCE_NUDGE": 6.5,
        "PRIORITY_SPECIALIST_REMINDER": 10.0,
    },
    "HIGH|AVERAGE": {
        "ROUTINE_EDUCATION_3M": -6.0,
        "LIFESTYLE_COACHING_1M": 2.5,
        "BIWEEKLY_CHECKIN_GLUCOSE": 7.5,
        "WEEKLY_ADHERENCE_NUDGE": 8.0,
        "PRIORITY_SPECIALIST_REMINDER": 10.5,
    },
    "HIGH|POOR": {
        "ROUTINE_EDUCATION_3M": -9.0,
        "LIFESTYLE_COACHING_1M": 0.5,
        "BIWEEKLY_CHECKIN_GLUCOSE": 5.5,
        "WEEKLY_ADHERENCE_NUDGE": 8.5,
        "PRIORITY_SPECIALIST_REMINDER": 11.5,
    },
}

# Điều chỉnh phần thưởng theo gánh nặng lâm sàng (ClinicalBurden)
_BURDEN_ACTION_BONUS: dict[str, dict[str, float]] = {
    "YOUNG_SIMPLE": {
        "ROUTINE_EDUCATION_3M": 0.8,
        "LIFESTYLE_COACHING_1M": 0.6,
        "BIWEEKLY_CHECKIN_GLUCOSE": -0.3,
        "WEEKLY_ADHERENCE_NUDGE": -0.2,
        "PRIORITY_SPECIALIST_REMINDER": -0.4,
    },
    "MIDDLE_RISK": {
        "ROUTINE_EDUCATION_3M": 0.0,
        "LIFESTYLE_COACHING_1M": 0.0,
        "BIWEEKLY_CHECKIN_GLUCOSE": 0.0,
        "WEEKLY_ADHERENCE_NUDGE": 0.0,
        "PRIORITY_SPECIALIST_REMINDER": 0.0,
    },
    "SENIOR_COMPLEX": {
        "ROUTINE_EDUCATION_3M": -1.2,
        "LIFESTYLE_COACHING_1M": -0.3,
        "BIWEEKLY_CHECKIN_GLUCOSE": 0.8,
        "WEEKLY_ADHERENCE_NUDGE": 0.7,
        "PRIORITY_SPECIALIST_REMINDER": 1.2,
    },
}


def infer_clinical_burden(patient_data: dict[str, Any] | None) -> str:
    """Xác định phân tầng gánh nặng lâm sàng (ClinicalBurden) từ Age, BloodPressure, BMI."""
    if not patient_data:
        return "MIDDLE_RISK"
    try:
        age = float(patient_data.get("Age", 35))
        bp = float(patient_data.get("BloodPressure", 72))
        bmi = float(patient_data.get("BMI", 26))
    except (TypeError, ValueError):
        return "MIDDLE_RISK"

    major_flags = int(age >= 45) + int(bp >= 90) + int(bmi >= 30)
    if major_flags >= 2 or (age >= 55 and major_flags >= 1):
        return "SENIOR_COMPLEX"
    if major_flags == 1 or age >= 35 or bp >= 80 or bmi >= 25:
        return "MIDDLE_RISK"
    return "YOUNG_SIMPLE"


def _build_27_state_reward_table() -> dict[str, dict[str, float]]:
    table: dict[str, dict[str, float]] = {}
    for risk in RISK_TIERS:
        for adherence in ADHERENCE_LEVELS:
            base = _BASE_REWARD_TABLE[f"{risk}|{adherence}"]
            for burden in CLINICAL_BURDENS:
                bonus = _BURDEN_ACTION_BONUS[burden]
                state_key = f"{risk}|{adherence}|{burden}"
                table[state_key] = {
                    act: round(base[act] + bonus[act], 4) for act in ACTION_IDS
                }
    return table


_SIMULATION_REWARD_TABLE: dict[str, dict[str, float]] = _build_27_state_reward_table()


class RLSimulationAgent:
    """Tabular Q-Learning 27 trạng thái mô phỏng nhắc tái khám & quỹ đạo 6 tháng."""

    def __init__(
        self,
        q_table_path: str | Path | None = None,
        alpha: float = 0.15,
        gamma: float = 0.9,
        seed: int = config.RANDOM_STATE,
    ) -> None:
        self.q_table_path: Path = config.resolve_path(
            q_table_path or "models/q_table.json"
        )
        self.alpha = alpha
        self.gamma = gamma
        self.seed = seed
        self.episodes_trained: int = 0
        self.mean_episode_reward: float = 0.0
        self.q_table: dict[str, dict[str, float]] = self._init_empty_q_table()

        if self.q_table_path.exists():
            self.load()
        else:
            self.train(episodes=5000)
            self.save()

    @staticmethod
    def _init_empty_q_table() -> dict[str, dict[str, float]]:
        return {state: {action: 0.0 for action in ACTION_IDS} for state in STATES}

    @staticmethod
    def normalize_state(
        risk_tier: str,
        adherence_level: str = "AVERAGE",
        clinical_burden: str = "MIDDLE_RISK",
    ) -> tuple[str, str, str, str]:
        risk = str(risk_tier or "MODERATE").strip().upper()
        if risk not in RISK_TIERS:
            risk = "MODERATE"

        adherence = str(adherence_level or "AVERAGE").strip().upper()
        if adherence not in ADHERENCE_LEVELS:
            adherence = "AVERAGE"

        burden = str(clinical_burden or "MIDDLE_RISK").strip().upper()
        if burden not in CLINICAL_BURDENS:
            burden = "MIDDLE_RISK"

        return f"{risk}|{adherence}|{burden}", risk, adherence, burden

    def _simulate_step(
        self, state: str, action: str, rng: random.Random
    ) -> tuple[str, float]:
        risk, adherence, burden = state.split("|")
        base_reward = _SIMULATION_REWARD_TABLE[state][action]
        reward = base_reward + rng.gauss(0.0, 0.5)

        adherence_idx = ADHERENCE_LEVELS.index(adherence)
        if action in (
            "WEEKLY_ADHERENCE_NUDGE",
            "PRIORITY_SPECIALIST_REMINDER",
            "BIWEEKLY_CHECKIN_GLUCOSE",
        ):
            if adherence_idx > 0 and rng.random() < 0.55:
                adherence_idx -= 1  # Cải thiện tuân thủ (POOR -> AVERAGE -> GOOD)
        elif action == "ROUTINE_EDUCATION_3M" and risk in ("MODERATE", "HIGH"):
            if adherence_idx < 2 and rng.random() < 0.4:
                adherence_idx += 1  # Nguy cơ cao nhưng nhắc quá thưa -> giảm tuân thủ

        risk_idx = RISK_TIERS.index(risk)
        if adherence_idx == 0 and risk_idx > 0:
            improve_prob = 0.25 if burden == "YOUNG_SIMPLE" else (0.20 if burden == "MIDDLE_RISK" else 0.14)
            if rng.random() < improve_prob:
                risk_idx -= 1
        elif adherence_idx == 2 and risk_idx < 2 and burden == "SENIOR_COMPLEX":
            if rng.random() < 0.12:
                risk_idx += 1

        next_state = f"{RISK_TIERS[risk_idx]}|{ADHERENCE_LEVELS[adherence_idx]}|{burden}"
        return next_state, reward

    def train(self, episodes: int = 5000, steps_per_episode: int = 10) -> dict[str, Any]:
        """Huấn luyện Tabular Q-Learning trên không gian 27 trạng thái x 5 hành động."""
        rng = random.Random(self.seed)
        self.q_table = self._init_empty_q_table()
        epsilon = 1.0
        epsilon_min = 0.05
        epsilon_decay = (epsilon_min / epsilon) ** (1.0 / max(episodes, 1))

        total_rewards: list[float] = []
        for _ in range(episodes):
            state = rng.choice(STATES)
            ep_reward = 0.0

            for _ in range(steps_per_episode):
                if rng.random() < epsilon:
                    action = rng.choice(ACTION_IDS)
                else:
                    action = max(ACTION_IDS, key=lambda a: self.q_table[state][a])

                next_state, reward = self._simulate_step(state, action, rng)
                best_next_q = max(self.q_table[next_state].values())
                current_q = self.q_table[state][action]
                self.q_table[state][action] = current_q + self.alpha * (
                    reward + self.gamma * best_next_q - current_q
                )
                state = next_state
                ep_reward += reward

            epsilon = max(epsilon_min, epsilon * epsilon_decay)
            total_rewards.append(ep_reward)

        self.episodes_trained = episodes
        self.mean_episode_reward = round(sum(total_rewards) / len(total_rewards), 4)
        return {
            "episodes": episodes,
            "state_space_size": len(STATES),
            "states_count": len(STATES),
            "actions_count": len(ACTION_IDS),
            "mean_episode_reward": self.mean_episode_reward,
        }

    def save(self) -> Path:
        self.q_table_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "algorithm": "Tabular Q-Learning (27-State Simulated Follow-Up Policy)",
            "state_space_size": len(STATES),
            "episodes": self.episodes_trained,
            "episodes_trained": self.episodes_trained,
            "mean_episode_reward": self.mean_episode_reward,
            "alpha": self.alpha,
            "gamma": self.gamma,
            "states": STATES,
            "actions": ACTIONS,
            "q_table": {
                state: {act: round(val, 4) for act, val in acts.items()}
                for state, acts in self.q_table.items()
            },
            "learned_policy": {
                state: max(ACTION_IDS, key=lambda a: self.q_table[state][a])
                for state in STATES
            },
        }
        self.q_table_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return self.q_table_path

    def load(self) -> None:
        data = json.loads(self.q_table_path.read_text(encoding="utf-8"))
        loaded_q = data.get("q_table", {})
        if set(loaded_q.keys()) != set(STATES):
            self.train(episodes=5000)
            self.save()
            return
        self.q_table = {
            state: {
                act: float(loaded_q[state].get(act, 0.0)) for act in ACTION_IDS
            }
            for state in STATES
        }
        self.episodes_trained = int(data.get("episodes", data.get("episodes_trained", 5000)))
        self.mean_episode_reward = float(data.get("mean_episode_reward", 0.0))

    def recommend(
        self,
        risk_tier: str,
        adherence_level: str = "AVERAGE",
        clinical_burden: str = "MIDDLE_RISK",
    ) -> dict[str, Any]:
        """Trả về khuyến nghị nhắc tái khám & giáo dục từ Q-table 27 trạng thái."""
        state_27, norm_risk, norm_adherence, norm_burden = self.normalize_state(
            risk_tier, adherence_level, clinical_burden
        )
        q_values = self.q_table[state_27]
        best_action = max(ACTION_IDS, key=lambda a: q_values[a])
        action_meta = ACTIONS[best_action]

        return {
            # Giữ khóa state="RISK|ADHERENCE" tương thích ngược, kèm state_27 đầy đủ 3 chiều
            "state": f"{norm_risk}|{norm_adherence}",
            "state_27": state_27,
            "state_space_size": len(STATES),
            "risk_tier": norm_risk,
            "adherence_level": norm_adherence,
            "clinical_burden": norm_burden,
            "recommended_action": best_action,
            "action_label": action_meta["label"],
            "action_description": action_meta["description"],
            "q_values": {act: round(val, 4) for act, val in q_values.items()},
            "episodes_trained": self.episodes_trained,
            "policy_note": (
                "Khuyến nghị từ RL mô phỏng 27 trạng thái (Tabular Q-Learning, tách biệt hoàn toàn "
                "khỏi luồng suy luận chẩn đoán DL/Rule), chỉ phục vụ nhắc lịch tái khám "
                "và giáo dục sức khỏe."
            ),
        }

    def simulate_6_month_trajectory(
        self,
        initial_prob: float,
        adherence_level: str = "AVERAGE",
        clinical_burden: str = "MIDDLE_RISK",
    ) -> dict[str, Any]:
        """Mô phỏng quỹ đạo xác suất nguy cơ 6 tháng (Tháng 0 -> Tháng 6) cho 3 mức tuân thủ."""
        p0 = max(0.01, min(0.99, float(initial_prob)))
        _, _, norm_selected_adh, norm_burden = self.normalize_state(
            "MODERATE", adherence_level, clinical_burden
        )

        # Hệ số điều chỉnh tốc độ chuyển biến nguy cơ theo gánh nặng lâm sàng
        burden_factor = {
            "YOUNG_SIMPLE": 1.15,
            "MIDDLE_RISK": 1.00,
            "SENIOR_COMPLEX": 0.85,
        }[norm_burden]

        # Tác động hàng tháng của hành động RL lên xu hướng thay đổi xác suất
        action_intensity = {
            "ROUTINE_EDUCATION_3M": 0.85,
            "LIFESTYLE_COACHING_1M": 1.00,
            "BIWEEKLY_CHECKIN_GLUCOSE": 1.10,
            "WEEKLY_ADHERENCE_NUDGE": 1.15,
            "PRIORITY_SPECIALIST_REMINDER": 1.25,
        }

        months = [0, 1, 2, 3, 4, 5, 6]
        trajectories: dict[str, list[float]] = {}
        trajectories_percent: dict[str, list[float]] = {}
        schedules_by_adh: dict[str, list[dict[str, Any]]] = {}

        for adh in ("POOR", "AVERAGE", "GOOD"):
            cur_p = p0
            series = [round(cur_p, 4)]
            series_pct = [round(cur_p * 100.0, 2)]
            schedule: list[dict[str, Any]] = []

            for m in months[1:]:
                tier = "LOW" if cur_p < 0.35 else ("MODERATE" if cur_p <= 0.65 else "HIGH")
                rec = self.recommend(tier, adh, norm_burden)
                act = rec["recommended_action"]
                intensity = action_intensity.get(act, 1.0)

                if adh == "GOOD":
                    # Tuân thủ tốt + hành động RL phù hợp -> giảm đều xác suất (sàn sinh học hợp lý)
                    rel_drop = 0.068 * burden_factor * intensity
                    floor_p = max(0.02, p0 * 0.32)
                    cur_p = max(floor_p, cur_p * (1.0 - rel_drop))
                elif adh == "AVERAGE":
                    # Tuân thủ trung bình -> giảm nhẹ
                    rel_drop = 0.025 * burden_factor * intensity
                    floor_p = max(0.02, p0 * 0.55)
                    cur_p = max(floor_p, cur_p * (1.0 - rel_drop))
                else:
                    # Tuân thủ kém -> xu hướng tăng nhẹ nguy cơ theo thời gian
                    drift = (0.022 / burden_factor) * (1.15 - 0.12 * intensity)
                    cur_p = min(0.98, cur_p + (1.0 - cur_p) * drift)

                series.append(round(cur_p, 4))
                series_pct.append(round(cur_p * 100.0, 2))
                schedule.append(
                    {
                        "month": m,
                        "projected_probability": round(cur_p, 4),
                        "projected_probability_percent": round(cur_p * 100.0, 2),
                        "risk_tier": tier,
                        "action": act,
                        "action_label": ACTIONS[act]["label"],
                    }
                )

            trajectories[adh] = series
            trajectories_percent[adh] = series_pct
            schedules_by_adh[adh] = schedule

        good_m6 = trajectories["GOOD"][-1]
        poor_m6 = trajectories["POOR"][-1]
        est_reduction_pct = round((poor_m6 - good_m6) * 100.0, 2)

        return {
            "months": months,
            "initial_probability": round(p0, 4),
            "initial_probability_percent": round(p0 * 100.0, 2),
            "clinical_burden": norm_burden,
            "selected_adherence": norm_selected_adh,
            "trajectories": trajectories,
            "trajectories_percent": trajectories_percent,
            "recommended_schedule": schedules_by_adh[norm_selected_adh],
            "estimated_6m_risk_reduction_pct": est_reduction_pct,
            "simulation_note": (
                "Quỹ đạo 6 tháng là mô phỏng hành vi tuân thủ từ chính sách Q-Learning 27 trạng thái "
                "(không phải tiên lượng lâm sàng cá thể)."
            ),
        }


def main() -> None:
    agent = RLSimulationAgent.__new__(RLSimulationAgent)
    agent.q_table_path = config.resolve_path("models/q_table.json")
    agent.alpha = 0.15
    agent.gamma = 0.9
    agent.seed = config.RANDOM_STATE
    agent.episodes_trained = 0
    agent.mean_episode_reward = 0.0
    agent.q_table = agent._init_empty_q_table()

    stats = agent.train(episodes=5000)
    saved_path = agent.save()

    print("=== HUẤN LUYỆN RL SIMULATION AGENT (27 TRẠNG THÁI, 5.000 EPISODES) ===")
    print(f"File Q-table        : {saved_path}")
    print(f"Episodes            : {stats['episodes']}")
    print(f"State space size    : {stats['state_space_size']} states x {stats['actions_count']} actions")
    print(f"Mean Episode Reward : {stats['mean_episode_reward']}")
    print("\nMẫu chính sách tối ưu (9 trạng thái MIDDLE_RISK):")
    for risk in RISK_TIERS:
        for adh in ADHERENCE_LEVELS:
            st = f"{risk}|{adh}|MIDDLE_RISK"
            best_act = max(ACTION_IDS, key=lambda a: agent.q_table[st][a])
            print(f"  {st:<30} -> {best_act} (Q={agent.q_table[st][best_act]:.2f})")


if __name__ == "__main__":
    main()
