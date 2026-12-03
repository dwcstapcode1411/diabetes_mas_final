"""Tác tử Học tăng cường mô phỏng (Tabular Q-Learning) tách biệt khỏi luồng chẩn đoán."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import config

RISK_TIERS: tuple[str, ...] = ("LOW", "MODERATE", "HIGH")
ADHERENCE_LEVELS: tuple[str, ...] = ("GOOD", "AVERAGE", "POOR")

STATES: list[str] = [
    f"{risk}|{adherence}"
    for risk in RISK_TIERS
    for adherence in ADHERENCE_LEVELS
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

# Bảng phần thưởng mô phỏng lâm sàng cho 9 trạng thái x 5 hành động
# Mục tiêu: cân bằng giữa hiệu quả phòng ngừa/theo dõi và tránh gây quá tải thông báo.
_SIMULATION_REWARD_TABLE: dict[str, dict[str, float]] = {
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


class RLSimulationAgent:
    """Tabular Q-Learning mô phỏng gợi ý nhắc tái khám & giáo dục sức khỏe."""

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
        self.q_table: dict[str, dict[str, float]] = self._init_empty_q_table()

        if self.q_table_path.exists():
            self.load()
        else:
            self.train(episodes=2000)
            self.save()

    @staticmethod
    def _init_empty_q_table() -> dict[str, dict[str, float]]:
        return {
            state: {action: 0.0 for action in ACTION_IDS} for state in STATES
        }

    @staticmethod
    def normalize_state(risk_tier: str, adherence_level: str) -> tuple[str, str, str]:
        risk = str(risk_tier or "MODERATE").strip().upper()
        if risk not in RISK_TIERS:
            risk = "MODERATE"

        adherence = str(adherence_level or "AVERAGE").strip().upper()
        if adherence not in ADHERENCE_LEVELS:
            adherence = "AVERAGE"

        return f"{risk}|{adherence}", risk, adherence

    def _simulate_step(
        self, state: str, action: str, rng: random.Random
    ) -> tuple[str, float]:
        risk, adherence = state.split("|")
        base_reward = _SIMULATION_REWARD_TABLE[state][action]
        reward = base_reward + rng.gauss(0.0, 0.5)

        # Mô phỏng chuyển dịch tuân thủ dựa trên mức độ phù hợp của hành động
        adherence_idx = ADHERENCE_LEVELS.index(adherence)
        if action in ("WEEKLY_ADHERENCE_NUDGE", "PRIORITY_SPECIALIST_REMINDER", "BIWEEKLY_CHECKIN_GLUCOSE"):
            if adherence_idx > 0 and rng.random() < 0.55:
                adherence_idx -= 1  # Cải thiện tuân thủ (POOR -> AVERAGE -> GOOD)
        elif action == "ROUTINE_EDUCATION_3M" and risk in ("MODERATE", "HIGH"):
            if adherence_idx < 2 and rng.random() < 0.4:
                adherence_idx += 1  # Nguy cơ cao nhưng nhắc quá thưa -> giảm tuân thủ

        # Nguy cơ giữ nguyên trong ngắn hạn hoặc cải thiện nhẹ khi tuân thủ GOOD
        risk_idx = RISK_TIERS.index(risk)
        if adherence_idx == 0 and risk_idx > 0 and rng.random() < 0.2:
            risk_idx -= 1

        next_state = f"{RISK_TIERS[risk_idx]}|{ADHERENCE_LEVELS[adherence_idx]}"
        return next_state, reward

    def train(self, episodes: int = 2000, steps_per_episode: int = 10) -> dict[str, Any]:
        """Huấn luyện Tabular Q-Learning trên môi trường mô phỏng."""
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
                    action = max(
                        ACTION_IDS, key=lambda a: self.q_table[state][a]
                    )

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
        return {
            "episodes": episodes,
            "states_count": len(STATES),
            "actions_count": len(ACTION_IDS),
            "mean_episode_reward": round(sum(total_rewards) / len(total_rewards), 4),
        }

    def save(self) -> Path:
        self.q_table_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "algorithm": "Tabular Q-Learning (Simulated Follow-Up Policy)",
            "episodes_trained": self.episodes_trained,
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
            self.train(episodes=2000)
            self.save()
            return
        self.q_table = {
            state: {
                act: float(loaded_q[state].get(act, 0.0)) for act in ACTION_IDS
            }
            for state in STATES
        }
        self.episodes_trained = int(data.get("episodes_trained", 2000))

    def recommend(self, risk_tier: str, adherence_level: str = "AVERAGE") -> dict[str, Any]:
        """Trả về khuyến nghị nhắc tái khám & giáo dục từ Q-table đã học."""
        state_key, norm_risk, norm_adherence = self.normalize_state(
            risk_tier, adherence_level
        )
        q_values = self.q_table[state_key]
        best_action = max(ACTION_IDS, key=lambda a: q_values[a])
        action_meta = ACTIONS[best_action]

        return {
            "state": state_key,
            "risk_tier": norm_risk,
            "adherence_level": norm_adherence,
            "recommended_action": best_action,
            "action_label": action_meta["label"],
            "action_description": action_meta["description"],
            "q_values": {act: round(val, 4) for act, val in q_values.items()},
            "episodes_trained": self.episodes_trained,
            "policy_note": (
                "Khuyến nghị từ RL mô phỏng (Tabular Q-Learning, tách biệt hoàn toàn "
                "khỏi luồng suy luận chẩn đoán DL/Rule), chỉ phục vụ nhắc lịch tái khám "
                "và giáo dục sức khỏe."
            ),
        }


def main() -> None:
    agent = RLSimulationAgent()
    stats = agent.train(episodes=2000)
    saved_path = agent.save()
    print("=== HUẤN LUYỆN RL SIMULATION AGENT HOÀN TẤT ===")
    print(f"Episodes : {stats['episodes']} | States: {stats['states_count']} | Actions: {stats['actions_count']}")
    print(f"Mean Episode Reward: {stats['mean_episode_reward']}")
    print(f"Đã lưu Q-table vào : {saved_path}")
    print("\nChính sách tối ưu cho 9 trạng thái:")
    for risk in RISK_TIERS:
        for adh in ADHERENCE_LEVELS:
            rec = agent.recommend(risk, adh)
            print(f"  - {rec['state']:<18} -> {rec['recommended_action']} ({rec['action_label']})")


if __name__ == "__main__":
    main()
