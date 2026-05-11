# Quick Reference - Team Structure & Responsibilities

## The 5-Person Team at a Glance

```
┌─────────────────────────────────────────────────────────────────┐
│         ROCKET LEAGUE AI PROJECT - TEAM STRUCTURE              │
└─────────────────────────────────────────────────────────────────┘

    👨‍🔬 PERSON 1              🎮 PERSON 2              🚀 PERSON 3
    ML/RL Engineer           Game Logic Dev           Skills Dev
    ┌──────────────┐        ┌──────────────┐       ┌──────────────┐
    │ OWNS:        │        │ OWNS:        │       │ OWNS:        │
    │ • RL Algos   │        │ • Decision   │       │ • Kickoff    │
    │ • Learning   │        │   Engine     │       │ • Aerial     │
    │ • Knowledge  │        │ • Strategies │       │ • Shooting   │
    │   Base       │        │ • Game       │       │ • Dribbling  │
    │              │        │   States     │       │ • Wall Play  │
    └──────────────┘        └──────────────┘       │ • Demo       │
                                                    │ • Opponent   │
                                                    │   Analysis   │
                                                    └──────────────┘

    🎨 PERSON 4              🔧 PERSON 5
    UI/Visualization         QA/Testing/Docs
    ┌──────────────┐        ┌──────────────┐
    │ OWNS:        │        │ OWNS:        │
    │ • Overlay    │        │ • Testing    │
    │ • GUI        │        │ • Documentation
    │ • Controls   │        │ • Code       │
    │ • HUD        │        │   Quality    │
    │              │        │ • DevOps     │
    └──────────────┘        └──────────────┘
```

---

## What Each Person Does (Super Simple)

| Person | Title | Main Job | First Week |
|--------|-------|----------|-----------|
| 1️⃣ | ML Engineer | Make algorithms fast & smart | Profile RL system |
| 2️⃣ | Logic Dev | Make decisions work | Document decision engine |
| 3️⃣ | Skills Dev | Make each skill work | Test each skill |
| 4️⃣ | UI Dev | Make it look good | Test UI & design mockups |
| 5️⃣ | QA/Docs | Make sure it's good | Create tests & docs |

---

## Key Files for Each Person

### Person 1: ML Engineer
```
core/
├── rl_algorithms.py          👈 MAIN FILE
├── adaptive_learner.py
├── advanced_ml.py
├── reward_calculator.py
└── rl_state.py

model/
├── rl_model_data.json        👈 Knowledge base
```

### Person 2: Game Logic Dev
```
game_logic/
├── decision_engine.py        👈 MAIN FILE (HUGE!)
├── strategy_manager.py
├── strategy_layer.py
├── match_state_detector.py
├── match_strategy_analyzer.py
└── team_controller.py

core/
└── all_algorithms.py         (Integration with algos)
```

### Person 3: Skills Dev
```
core/
├── kickoff_ai.py
├── aerial_controller.py
├── dribbling_ai.py
├── shot_accuracy.py
├── shot_selector.py
├── wall_play_ai.py
├── fake_shot_ai.py
├── ball_prediction.py
└── opponent_analyzer.py

game_logic/
├── ability_discovery.py
├── ability_strategy.py
└── team_ability_strategy.py
```

### Person 4: UI Dev
```
visualization/
└── overlay_renderer.py       👈 In-game visuals

gui/
└── control_panel.py          👈 GUI (incomplete)

runtime/
├── launcher.py               👈 Launch interface
├── run_match.py
└── rl_ai_bot.cfg
```

### Person 5: QA/Docs
```
tests/
└── (Create tests here)

documentation/
├── algorithm_explanation.txt
├── ai_architecture.md
└── reward_system.md          👈 Expand these

Root files:
├── README.md                 (Update)
├── requirements.txt          (Manage)
└── Dockerfile                (If needed)
```

---

## 4-Week Timeline in a Nutshell

```
WEEK 1: ASSESSMENT
├─ Person 1: Profile RL → Performance Report
├─ Person 2: Document Logic → Flow Diagrams
├─ Person 3: Test Skills → Success Matrix
├─ Person 4: Check UI → Mockups
└─ Person 5: Code Quality → Bug Report

WEEK 2-3: FIX & OPTIMIZE (4 Parallel Streams)
├─ Stream A (P1+2): Algorithm Optimization
├─ Stream B (P3): Skill Improvements
├─ Stream C (P4): UI Completion
└─ Stream D (P5): Testing & Code Quality

WEEK 4: FINALIZE
├─ Full System Testing
├─ Complete Documentation
├─ Final Optimizations
└─ Deploy/Release
```

---

## Success Metrics (What Matters)

### Person 1: ML Engineer
- ✅ Decisions made in < 100ms
- ✅ RL algorithms converging properly
- ✅ Knowledge base validated

### Person 2: Game Logic Dev
- ✅ Decisions < 50ms
- ✅ State detection > 95% accurate
- ✅ No decision deadlocks

### Person 3: Skills Dev
- ✅ Each skill has measured success rate
- ✅ Shot accuracy > 40%
- ✅ Weak skills identified

### Person 4: UI Dev
- ✅ Overlay renders > 30 FPS
- ✅ All controls responsive
- ✅ GUI design complete

### Person 5: QA/Docs
- ✅ 30% test coverage
- ✅ All modules documented
- ✅ Zero linting errors

---

## Communication Rules

**Weekly Meetings**:
- Monday: 30 min status update (each person: 5 min)
- Friday: 30 min integration test + planning

**Code Review**:
- Person #5 reviews all PRs
- 24-hour turnaround target
- Use GitHub Pull Requests

**Bug Reports**:
- Create GitHub issue
- Include: steps to reproduce, expected vs. actual
- Priority labels: CRITICAL, HIGH, MEDIUM, LOW

**Documentation**:
- Everyone documents their own code
- Person #5 reviews completeness
- Markdown format in GitHub

---

## Questions to Ask

1. "What's the win rate right now?" (baseline)
2. "Are there known bugs?" (prioritize)
3. "How fast does it need to be?" (performance target)
4. "Who will use this?" (requirements)
5. "What's considered 'success'?" (definition of done)

---

## First 24 Hours Checklist

- [ ] Everyone reads: `TEAM_ROLES_AND_RESPONSIBILITIES.md`
- [ ] Everyone reads: `PROJECT_ACTION_PLAN.md`
- [ ] Everyone reviews: Their own code section
- [ ] Everyone makes: Slack/Teams channel
- [ ] Everyone creates: GitHub account (if needed)
- [ ] Person #5 sets up: Issue tracker + PR template
- [ ] Team confirms: Meeting schedule

---

## File Directory Reference

```
RocketLeague_AI_Project/
│
├── 📋 TEAM_MEETING_SUMMARY.md          (Everyone reads)
├── 👥 TEAM_ROLES_AND_RESPONSIBILITIES.md (Everyone reads)
├── 📅 PROJECT_ACTION_PLAN.md            (Everyone reads)
├── 💬 MEETING_TALKING_POINTS.md         (Use in meeting)
├── 📌 QUICK_REFERENCE.md                (This file)
│
├── 🤖 core/                            (P1 & P3)
│   ├── rl_algorithms.py
│   ├── adaptive_learner.py
│   ├── reward_calculator.py
│   ├── all_algorithms.py
│   └── ... (skill files)
│
├── 🎮 game_logic/                      (P2)
│   ├── decision_engine.py              (MAIN!)
│   ├── strategy_manager.py
│   └── ... (other logic)
│
├── 🎨 visualization/                   (P4)
│   └── overlay_renderer.py
│
├── 🖥️ gui/                             (P4)
│   └── control_panel.py
│
├── ⚙️ runtime/                         (All)
│   ├── launcher.py
│   ├── run_match.py
│   └── rl_ai_bot.cfg
│
├── 📁 model/                           (P1)
│   └── rl_model_data.json
│
├── 📚 documentation/                   (P5)
│   ├── algorithm_explanation.txt
│   └── ai_architecture.md
│
├── 🧪 tests/                           (P5)
│   └── (Create here)
│
└── 📖 README.md, requirements.txt, etc (All)
```

---

## Quick Decision Tree

```
"I found a bug in..."

    ├─ RL algorithm?           → Person 1
    ├─ Decision making?        → Person 2
    ├─ A skill (shoot, aerial)?→ Person 3
    ├─ UI or overlay?          → Person 4
    ├─ Tests or docs?          → Person 5
    └─ Not sure?               → Person 5 (QA)
```

---

## Keyboard Controls (For Testing)

| Key | Mode | Person to Test |
|-----|------|----------------|
| M | Manual (human control) | P4 |
| N | Balanced | P2 |
| B | Attack | P2 |
| V | Defense | P2 |
| P | Reset learning | P1 |

---

## Critical Files (Read First)

1. `README.md` - Project overview
2. `TEAM_ROLES_AND_RESPONSIBILITIES.md` - Your job
3. `PROJECT_ACTION_PLAN.md` - The plan
4. Your person's main file:
   - P1: `core/rl_algorithms.py`
   - P2: `game_logic/decision_engine.py`
   - P3: `core/kickoff_ai.py` (start here)
   - P4: `visualization/overlay_renderer.py`
   - P5: `tests/` + `documentation/`

---

## Good Luck! 🚀

"We have a month to make this great. Let's go!"

Questions? → Person 5 (QA) coordinates help
