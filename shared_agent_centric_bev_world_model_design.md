# Shared Agent-Centric BEV World Model for End-to-End Driving

## 1. Research Objective

### Task

The final task is **camera-based End-to-End Driving**.

\[
\left(I_{t-K:t},\; s_t^{ego},\; R\right)
\rightarrow
\hat{\tau}_{ego}
\]

- \(I_{t-K:t}\): multi-camera image history
- \(s_t^{ego}\): ego state
- \(R\): navigation route or command
- \(\hat{\tau}_{ego}\): final ego trajectory

The proposed world model is not a separate multi-agent trajectory prediction task.  
It is an **internal future reasoning module** used to improve ego planning.

### Core Hypothesis

Existing latent world models commonly predict a future scene conditioned primarily on the ego plan:

\[
\hat{B}_{t+h}
=
W\left(B_t,\hat{\tau}_{ego}\right)
\]

The proposed model treats the ego and surrounding traffic participants as a common set of acting entities:

\[
\mathcal{A}
=
\left\{
ego,\; agent_1,\ldots,agent_N
\right\}
\]

For each actor \(i\), the model predicts how its local world evolves under the joint motion plans of all relevant actors:

\[
\hat{U}_{i,t+h}
=
W_{\theta}^{shared}
\left(
U_{i,t},
\hat{\tau}_{i}^{(i)},
\left\{\hat{\tau}_{j}^{(i)}\right\}_{j\neq i},
e_{c_i},
e_{r_i}
\right)
\]

- \(U_{i,t}\): agent-centric local BEV latent
- \(\hat{\tau}_{j}^{(i)}\): trajectory of actor \(j\), represented in actor \(i\)'s coordinate frame
- \(e_{c_i}\): class condition
- \(e_{r_i}\): role condition
- \(W_{\theta}^{shared}\): shared world transition model

### Main Message

> Existing E2E world models imagine how the scene evolves under the ego plan.  
> The proposed model imagines how the local world evolves around every traffic participant under their joint motion plans.

---

## 2. Model Overview

```mermaid
flowchart TD
    A[Multi-camera Images<br/>Ego State<br/>Navigation] --> B[Image Backbone]
    B --> C[BEV Encoder]
    C --> D[Global Ego-Centric BEV<br/>B_t]

    D --> E[Agent Query Extractor]
    E --> F[Ego + Agent Queries<br/>Q_t]

    D --> G[Global BEV Context]
    F --> H[Unified Motion Decoder]
    G --> H

    H --> I[Joint Initial Trajectories<br/>tau_ego, tau_1, ..., tau_N]

    D --> J[Agent-Centric BEV Crop]
    F --> J
    J --> K[Local BEV Latents<br/>U_ego, U_1, ..., U_N]

    I --> L[Coordinate Canonicalization]
    F --> L
    L --> M[Relative Joint Trajectories<br/>tau_j in frame i]

    K --> N[Shared Interaction Backbone]
    M --> N
    F --> N

    N --> O[Class-Conditioned Dynamics Adapters]
    O --> P[Predicted Agent-Wise Future Latents<br/>U_hat_i,t+h]

    P --> Q[Future Aggregator]
    G --> Q
    Q --> R[Future-Aware Ego Refiner]
    I --> R

    R --> S[Final Ego Trajectory]
```

### Compact Pipeline

```text
Multi-camera Images + Ego State + Navigation
                    │
                    ▼
             BEV Encoder
                    │
                    ▼
       Global Ego-Centric BEV B_t
          range: ±50 m × ±50 m
                    │
        ┌───────────┴───────────┐
        ▼                       ▼
 Agent Query Extraction    Global BEV Context
 ego + surrounding agents
        │
        ▼
 Unified Motion Decoder
 {τ_ego, τ_1, ..., τ_N}
        │
        ▼
 Coordinate Canonicalization
        │
 ┌──────┴──────────────────────────┐
 ▼                                 ▼
Agent-Centric Local BEV U_i   Relative Joint Motion
front/back ±30 m             {τ_j^(i)} and r_ij
left/right ±10 m
 └───────────────┬─────────────────┘
                 ▼
       Shared Interaction Backbone
                 │
                 ▼
     Class-Conditioned Dynamics Adapter
                 │
                 ▼
     Agent-Wise Future Latents {Û_i}
                 │
                 ▼
       Future-Aware Ego Refiner
                 │
                 ▼
         Final Ego Trajectory
```

---

## 3. Global Scene Representation

### 3.1 Global BEV

The global scene is represented in the current ego coordinate frame:

\[
B_t^{ego}
\in
\mathbb{R}^{C\times H\times W}
\]

Recommended metric range:

\[
x,y\in[-50,50]\text{ m}
\]

The global BEV retains:

- road topology
- lane geometry
- crosswalks
- traffic lights
- free space
- distant agents
- navigation context
- untracked or weakly detected regions

The global perception range should follow the selected E2E baseline.  
The world-model range is separately defined by agent-centric local crops.

### 3.2 No Mandatory Generic Scene Query

The initial design does not require generic `scene queries`.

The representation is divided as:

\[
Z_t
=
\left(
B_t^{ego},
Q_t^{agent}
\right)
\]

- Dense BEV: background and global context
- Agent queries: acting entities

Generic scene queries may later be introduced as `World Context Tokens` for efficiency, but they are not part of the core contribution.

---

## 4. Unified Ego-Agent Representation

### 4.1 Actor Set

\[
Q_t
=
\left\{
q_{ego,t},
q_{1,t},
\ldots,
q_{N,t}
\right\}
\]

The ego is represented as one actor query rather than as a completely separate architectural object.

### 4.2 Agent Query

\[
q_{i,t}
=
q_{i,t}^{BEV}
+
e_{i,t}^{state}
+
e_i^{class}
+
e_i^{role}
+
e_{i,t}^{history}
\]

#### BEV Feature

\[
q_{i,t}^{BEV}
=
\operatorname{Sample}
\left(
B_t,p_{i,t}
\right)
\]

This can be implemented with deformable attention, ROI sampling, or query-to-BEV cross-attention.

#### State Embedding

\[
e_{i,t}^{state}
=
\operatorname{MLP}
\left[
x_i,\;y_i,\;\cos\psi_i,\;\sin\psi_i,\;
v_{x,i},\;v_{y,i},\;a_i,\;l_i,\;w_i
\right]
\]

#### Class Token

\[
e_i^{class}
\in
\left\{
e_{vehicle},
e_{pedestrian},
e_{cyclist}
\right\}
\]

#### Role Token

\[
e_i^{role}
\in
\left\{
e_{ego},
e_{surrounding}
\right\}
\]

`Class` and `Role` must be separated.

- Ego and surrounding cars belong to the same vehicle class.
- Ego and surrounding cars have different roles in the final E2E task.

---

## 5. Agent Selection

The perception model may retain all detected agents within the global BEV, while the world model explicitly processes only relevant actors.

### Recommended Initial Setting

- Ego: always included
- Explicit surrounding actors: top \(K=8\)
- Global perception range: \(\pm 50\) m
- Explicit world-model actor range: approximately 35–40 m from ego

### Interaction Relevance Score

\[
s_i
=
\lambda_d \frac{1}{d_i+\epsilon}
+
\lambda_t \frac{1}{TTC_i+\epsilon}
+
\lambda_r \mathbb{1}
\left[
\text{route conflict}
\right]
+
\lambda_l \mathbb{1}
\left[
\text{same or intersecting lane}
\right]
\]

The top-\(K\) agents are selected using \(s_i\).

Distant agents remain represented in the global BEV but are not assigned a separate local world-model branch.

---

## 6. Unified Motion Decoder

The motion decoder predicts initial trajectories for ego and surrounding actors.

\[
\left\{
\hat{\tau}_i^0
\right\}_{i=0}^{N}
=
P_{\phi}
\left(
B_t,Q_t,R
\right)
\]

### Shared Motion Reasoning

\[
h_i
=
P_{shared}
\left(
q_i,Q_t,B_t
\right)
\]

### Class-Conditioned Motion Adapter

\[
\hat{\tau}_i^0
=
P_{c_i}
\left(
h_i
\right)
\]

Recommended structure:

```text
Shared Interaction Decoder
        │
        ├─ Vehicle Motion Adapter
        ├─ Pedestrian Motion Adapter
        └─ Cyclist Motion Adapter
```

This preserves shared interaction reasoning while allowing heterogeneous physical behavior.

### Ego Navigation Conditioning

Only the ego query receives explicit navigation conditioning:

\[
q_{ego}^{nav}
=
q_{ego}
+
E_{route}(R)
\]

Surrounding agents use inferred intent from history, map context, and interactions.

---

## 7. Agent-Centric Coordinate Canonicalization

### 7.1 Motivation

The global BEV is ego-centric.  
A surrounding actor is represented relative to the ego.

To apply one world transition model to every actor, each actor receives a canonical local coordinate frame.

### 7.2 Local Coordinate Transform

For actor \(i\):

\[
p^{ego}
=
R(\psi_i)p^{(i)}+t_i
\]

Equivalently:

\[
p^{(i)}
=
R(-\psi_i)
\left(
p^{ego}-t_i
\right)
\]

The actor is placed at the local origin with a canonical heading.

### 7.3 Agent-Centric Local BEV

\[
U_{i,t}
=
\operatorname{CropWarp}
\left(
B_t^{ego},
T_{ego\rightarrow i,t}
\right)
\]

Recommended initial metric range:

\[
x_i^{local}\in[-30,30]\text{ m}
\]

\[
y_i^{local}\in[-10,10]\text{ m}
\]

Thus, each local world covers:

- front: 30 m
- rear: 30 m
- left: 10 m
- right: 10 m

The same range is applied to ego and surrounding actors.

### 7.4 Local BEV Tokenization

A full local grid may be too expensive.

Recommended implementation:

```text
Metric crop: 60 m × 20 m
Initial grid: 120 × 40 at 0.5 m/cell
Convolutional downsampling
TokenLearner or pooling
Final tokens: 8–32 tokens per actor
```

---

## 8. Relative Joint Motion Representation

All predicted trajectories are initially represented in the current ego frame.

\[
\hat{\tau}_j^{ego}
\]

For actor \(i\), every trajectory is transformed into actor \(i\)'s coordinate frame:

\[
\hat{\tau}_j^{(i)}
=
T_{ego\rightarrow i,t}
\hat{\tau}_j^{ego}
\]

### Pairwise Relation Feature

\[
r_{ij}
=
\left[
\Delta x_{ij},
\Delta y_{ij},
\Delta\psi_{ij},
\Delta v_{ij},
TTC_{ij},
laneRel_{ij},
class_i,
class_j
\right]
\]

### Interaction Context

\[
C_i
=
\operatorname{InteractionAttn}
\left(
[q_i,E_{\tau}(\hat{\tau}_i^{(i)})],
\left\{
[q_j,E_{\tau}(\hat{\tau}_j^{(i)}),r_{ij}]
\right\}_{j\neq i}
\right)
\]

### Interaction Mask

Actor pairs may attend to one another if at least one condition holds:

- distance below threshold
- TTC below threshold
- same lane
- intersecting lane
- route conflict
- spatial overlap within the rollout horizon

---

## 9. Shared Agent-Centric World Model

### 9.1 Core Transition

\[
\hat{U}_{i,t+h}
=
W_{\theta}^{shared}
\left(
U_{i,t},
E_{\tau}(\hat{\tau}_i^{(i)}),
C_i,
e_{c_i},
e_{r_i}
\right)
\]

The same world-model parameters are applied to:

- ego
- vehicle agents
- pedestrians
- cyclists

### 9.2 Shared Interaction Backbone

The shared backbone learns common traffic interaction rules:

- collision avoidance
- yielding
- right-of-way
- following
- merging
- overtaking
- crossing interaction

### 9.3 Class-Conditioned Dynamics Adapter

Complete parameter sharing may underfit heterogeneous actor dynamics.  
The proposed full design therefore includes class-conditioned adaptation.

Recommended formulation:

\[
H_i
=
W_{shared}
\left(
U_{i,t},
E_{\tau}(\hat{\tau}_i^{(i)}),
C_i
\right)
\]

\[
\hat{U}_{i,t+h}
=
A_{c_i}
\left(
H_i
\right)
\]

where \(A_{c_i}\) is a lightweight class-specific adapter.

Alternative implementation with FiLM or Conditional LayerNorm:

\[
\operatorname{CLN}_{c_i}(x)
=
\gamma(c_i)
\odot
\operatorname{LN}(x)
+
\beta(c_i)
\]

### Recommended Initial Architecture

- Local token encoder: 2 convolutional blocks
- Interaction transformer: 2–4 layers
- Hidden dimension: 256
- Attention heads: 8
- Local tokens: 16 per actor
- Class adapter: 2-layer MLP or bottleneck adapter
- Multi-horizon output heads: \(h\in\{1,2,4\}\) seconds

---

## 10. Future Supervision

### 10.1 Teacher BEV

Future multi-camera images are encoded using a teacher BEV encoder:

\[
B_{t+h}^{*}
=
\operatorname{sg}
\left[
E_{BEV}^{teacher}
\left(
I_{t+h}
\right)
\right]
\]

`sg` denotes stop-gradient.

The teacher may be:

- a frozen copy of the BEV encoder
- an EMA teacher
- a separately pretrained BEV encoder

### 10.2 Future Agent-Centric Target

Using the future actor pose:

\[
U_{i,t+h}^{*}
=
\operatorname{CropWarp}
\left(
B_{t+h}^{*},
T_{ego(t+h)\rightarrow i(t+h)}
\right)
\]

Both current and future local latents are canonicalized in the corresponding actor frame.

### 10.3 Validity Mask

The target is valid only when:

- the actor exists at \(t+h\)
- the actor ID is matched
- the local target lies inside the source BEV support
- the future observation is available

\[
m_{i,h}\in\{0,1\}
\]

---

## 11. Future-Aware Ego Planning Refiner

### 11.1 Initial Ego Plan

\[
\hat{\tau}_{ego}^{0}
=
P_{ego}^{initial}
\left(
q_{ego},B_t,R
\right)
\]

### 11.2 Future Actor Summary

Each future local latent is pooled:

\[
f_{i,h}
=
\operatorname{Pool}
\left(
\hat{U}_{i,t+h}
\right)
\]

The ego query attends to predicted actor futures:

\[
q_{ego}^{future}
=
\operatorname{CrossAttn}
\left(
q_{ego},
\left\{
f_{i,h}
\right\}_{i,h}
\right)
\]

### 11.3 Final Ego Plan

\[
\hat{\tau}_{ego}^{final}
=
P_{ego}^{refine}
\left(
q_{ego}^{future},
\hat{\tau}_{ego}^{0},
R
\right)
\]

The refiner may predict a trajectory residual:

\[
\hat{\tau}_{ego}^{final}
=
\hat{\tau}_{ego}^{0}
+
\Delta\hat{\tau}_{ego}
\]

Residual refinement is recommended for training stability.

---

## 12. Loss Functions

### 12.1 Initial Ego Planning Loss

\[
\mathcal{L}_{ego}^{initial}
=
\sum_h
\left\|
\hat{p}_{ego,h}^{0}
-
p_{ego,h}^{GT}
\right\|_1
\]

### 12.2 Final Ego Planning Loss

\[
\mathcal{L}_{ego}^{final}
=
\sum_h
\left\|
\hat{p}_{ego,h}^{final}
-
p_{ego,h}^{GT}
\right\|_1
\]

### 12.3 Agent Motion Loss

\[
\mathcal{L}_{agent}
=
\frac{1}{N}
\sum_{i=1}^{N}
w_{c_i}
\sum_h
\left\|
\hat{p}_{i,h}
-
p_{i,h}^{GT}
\right\|_1
\]

Class weight \(w_{c_i}\) compensates for class imbalance.

### 12.4 Heading Loss

\[
\mathcal{L}_{heading}
=
\sum_{i,h}
\left[
1-
\cos
\left(
\hat{\psi}_{i,h}
-
\psi_{i,h}^{GT}
\right)
\right]
\]

### 12.5 Agent-Wise World-Model Loss

\[
\mathcal{L}_{AWM}
=
\frac{
\sum_{i,h}
m_{i,h}
D
\left(
\hat{U}_{i,t+h},
\operatorname{sg}
\left[
U_{i,t+h}^{*}
\right]
\right)
}{
\sum_{i,h}m_{i,h}
}
\]

Possible distance functions:

- MSE
- cosine distance
- normalized feature regression
- VICReg-style feature loss
- masked latent reconstruction

Initial recommendation: normalized MSE + cosine similarity.

### 12.6 Dynamic-Region Weighted Loss

To prevent static-copy shortcuts:

\[
\mathcal{L}_{AWM}^{weighted}
=
\lambda_{dyn}\mathcal{L}_{dynamic}
+
\lambda_{static}\mathcal{L}_{static}
\]

with:

\[
\lambda_{dyn}>\lambda_{static}
\]

Dynamic regions may be defined using future boxes, occupancy changes, or flow magnitude.

### 12.7 World-Trajectory Consistency Loss

Decode actor position or occupancy from predicted local futures:

\[
\hat{x}_{i,t+h}^{WM}
=
D_{state}
\left(
\hat{U}_{i,t+h}
\right)
\]

\[
\mathcal{L}_{cons}
=
\sum_{i,h}
\left\|
\hat{x}_{i,t+h}^{WM}
-
\hat{\tau}_i(h)
\right\|_1
\]

### 12.8 Total Loss

\[
\mathcal{L}
=
\lambda_{ei}\mathcal{L}_{ego}^{initial}
+
\lambda_{ef}\mathcal{L}_{ego}^{final}
+
\lambda_a\mathcal{L}_{agent}
+
\lambda_h\mathcal{L}_{heading}
+
\lambda_w\mathcal{L}_{AWM}^{weighted}
+
\lambda_c\mathcal{L}_{cons}
\]

---

## 13. Training Strategy

### Stage 1. Base E2E Pretraining

Train or load the base E2E planner:

\[
B_t,Q_t
\rightarrow
\hat{\tau}_{ego}^{0},
\left\{
\hat{\tau}_i
\right\}
\]

The objective is to obtain stable BEV and actor queries.

### Stage 2. Oracle World-Model Pretraining

Use:

- GT actor boxes
- GT instance IDs
- GT trajectories
- frozen or slowly updated BEV encoder

\[
U_{i,t},
\left\{
\tau_j^{GT,(i)}
\right\}
\rightarrow
\hat{U}_{i,t+h}
\]

This isolates the world-model learning problem from motion prediction errors.

### Stage 3. Scheduled Trajectory Conditioning

Replace GT trajectories with predicted trajectories gradually.

\[
\tau_i^{cond}
=
\begin{cases}
\tau_i^{GT}, & \text{with probability }p\\
\hat{\tau}_i, & \text{with probability }1-p
\end{cases}
\]

Schedule:

```text
Early training:       p = 1.0
Middle training:      p = 0.5
Late training:        p = 0.0
```

### Stage 4. Future-Aware Planning Refinement

Connect predicted future actor latents to the ego refiner.

Initially freeze:

- BEV encoder
- motion decoder
- world model

Train only the future aggregator and ego refiner.

Then jointly fine-tune the full system with a reduced learning rate.

### Stage 5. Full E2E Fine-Tuning

Final inference path:

```text
Images
→ BEV
→ Agent Queries
→ Predicted Joint Trajectories
→ Agent-Centric World Prediction
→ Ego Refinement
→ Final Ego Trajectory
```

No GT future information is used at inference.

---

## 14. Deterministic and Multimodal Design

### Current Version

The initial full model uses one deterministic or best-mode trajectory per actor.

\[
\hat{\tau}_i
=
\operatorname*{argmax}_{k}
p
\left(
\tau_i^{(k)}
\right)
\]

This reduces implementation and evaluation complexity.

### Planned Extension

Future work may introduce:

- multi-modal agent trajectories
- latent intent token
- stochastic world transition
- multiple future world hypotheses
- risk-aware ego planning

Possible extension:

\[
\hat{U}_{i,t+h}^{(k)}
=
W
\left(
U_{i,t},
\mathcal{T}^{(k)}
\right)
\]

\[
\hat{\tau}_{ego}
=
\arg\min_{\tau}
\mathbb{E}_{k}
\left[
Cost
\left(
\tau,\hat{U}^{(k)}
\right)
\right]
\]

This is intentionally excluded from the first implementation.

---

# 15. Experimental Questions

The experiments must answer the following questions.

## Q1. Does future world supervision improve E2E driving?

Compare the base E2E model with an ego-only latent world model.

## Q2. Does joint ego-agent conditioning outperform ego-only conditioning?

Compare ego-only and joint-trajectory-conditioned global world models.

## Q3. Does agent-centric canonicalization improve representation learning?

Compare global future BEV prediction with actor-local future BEV prediction.

## Q4. Is a shared world transition beneficial?

Compare:

- completely separate ego/agent models
- fully shared model
- shared backbone + class-conditioned adapters

## Q5. Does the world-model output improve planning beyond motion prediction?

Compare:

- agent trajectory auxiliary supervision only
- predicted agent trajectories directly provided to ego refiner
- predicted agent-wise future BEV provided to ego refiner

## Q6. Does the model actually use trajectory conditioning?

Evaluate with trajectory removal, shuffling, and counterfactual perturbation.

## Q7. Which actor classes benefit from class-conditioned dynamics?

Report vehicle, pedestrian, and cyclist results separately.

---

# 16. Main Baselines

## 16.1 Base E2E Baselines

Select one main backbone and keep its perception range and training setup unchanged.

Candidates:

- UniAD-style dense BEV and persistent agent queries
- VAD-style BEV planning
- SparseDrive-style sparse instance representation
- GenAD or another available E2E planner

Recommended choice depends on implementation availability:

- Dense BEV local crop required: UniAD/VAD-style backbone
- Query-only implementation preferred: SparseDrive-style backbone

## 16.2 World-Model Baselines

### Base E2E

\[
B_t,Q_t
\rightarrow
\hat{\tau}_{ego}
\]

### Ego-Only LAW-Style World Model

\[
B_t,\hat{\tau}_{ego}
\rightarrow
\hat{B}_{t+h}
\]

### Ego-Only WoTE-Style Future BEV

\[
B_t,\hat{\tau}_{ego}^{(k)}
\rightarrow
\hat{B}_{t+h}^{(k)}
\]

### Joint Global BEV World Model

\[
B_t,
\left\{
\hat{\tau}_i
\right\}
\rightarrow
\hat{B}_{t+h}
\]

### Full Shared Agent-Centric World Model

\[
U_{i,t},
\left\{
\hat{\tau}_j^{(i)}
\right\}
\rightarrow
\hat{U}_{i,t+h}
\]

## 16.3 Agent-Interaction Baselines

Relevant comparison categories:

- motion forecasting auxiliary head
- joint ego-agent motion refinement
- sparse instance rollout
- multi-agent latent rollout
- reactive agent modeling

When direct code reproduction is unavailable, construct controlled variants within the same backbone.

---

# 17. Core Ablation Table

| ID | Global WM | Agent-Conditioned | Agent-Centric | Shared WM | Class Adapter | Future Refiner |
|---|---:|---:|---:|---:|---:|---:|
| A0 | No | No | No | No | No | No |
| A1 | Ego-only | No | No | No | No | No |
| A2 | Joint | Yes | No | No | No | No |
| A3 | No | Yes | Yes | No | No | No |
| A4 | No | Yes | Yes | Yes | No | No |
| A5 | No | Yes | Yes | Yes | Yes | No |
| A6 | No | Yes | Yes | Yes | Yes | Yes |

Interpretation:

- A0 → A1: effect of future latent supervision
- A1 → A2: effect of joint ego-agent conditioning
- A2 → A3: effect of agent-centric canonicalization
- A3 → A4: effect of parameter sharing
- A4 → A5: effect of class-conditioned dynamics
- A5 → A6: effect of using imagined futures for final planning

---

# 18. Detailed Ablations

## 18.1 Coordinate Representation

- Global ego-centric BEV only
- Agent-local crop without rotation
- Agent-local crop with heading canonicalization
- Relative trajectory only
- Relative trajectory + pairwise relation features

## 18.2 World-Model Parameter Sharing

- Separate ego WM and agent WM
- Separate WM per class
- Fully shared WM
- Shared backbone + class-specific output head
- Shared backbone + class-conditioned adapter
- Shared backbone + Conditional LayerNorm

Recommended expected final model:

> Shared backbone + class-conditioned adapter

## 18.3 Local Range

- \(40\times20\) m
- \(60\times20\) m
- \(60\times30\) m
- \(80\times30\) m
- global \(100\times100\) m

Analyze:

- interaction coverage
- boundary validity ratio
- GPU memory
- inference latency
- planning performance

## 18.4 Number of Explicit Actors

- ego only
- ego + 4 actors
- ego + 8 actors
- ego + 16 actors
- all actors

## 18.5 Actor Selection

- nearest distance
- TTC ranking
- route-conflict ranking
- learned relevance
- combined interaction score

## 18.6 Future Horizons

- 1 s only
- 2 s only
- 4 s only
- 1/2/4 s multi-horizon
- autoregressive rollout

The initial model should use parallel multi-horizon prediction rather than autoregressive rollout.

## 18.7 Local Token Count

- 4 tokens
- 8 tokens
- 16 tokens
- 32 tokens
- full local grid

## 18.8 Trajectory Conditioning

- no trajectory
- ego trajectory only
- self trajectory only
- all actor trajectories
- all actor trajectories + pairwise relations

## 18.9 Class Conditioning

- no class input
- class token in query only
- class-specific motion adapter only
- class-conditioned world model only
- class token + motion adapter + world adapter

## 18.10 World-Model Target

- future actor state
- future occupancy
- future global BEV
- future agent-centric BEV
- global + agent-centric BEV
- feature regression + state consistency

## 18.11 Planner Integration

- auxiliary WM loss only
- pooled future features concatenated to ego query
- cross-attention to future actor features
- residual trajectory refinement
- full trajectory decoding from future features

---

# 19. Critical Diagnostic Experiments

## 19.1 Trajectory Removal Test

Replace trajectory conditions with zeros:

\[
W
\left(
U_i,\mathbf{0}
\right)
\]

If the result is nearly unchanged, the world model may ignore action conditioning.

## 19.2 Trajectory Shuffle Test

Shuffle trajectories among actors within a scene.

\[
\hat{\tau}_i
\leftarrow
\hat{\tau}_{\pi(i)}
\]

A valid action-conditioned world model should suffer a measurable degradation.

## 19.3 Counterfactual Trajectory Test

Modify one actor trajectory:

- keep → brake
- keep lane → merge
- wait → cross
- ego yield → ego proceed

Measure whether predicted local futures change consistently around relevant actors.

## 19.4 Static Copy Baseline

\[
\hat{U}_{i,t+h}=U_{i,t}
\]

The learned model must outperform this baseline, particularly in dynamic regions.

## 19.5 Ego-Agent Role Swap

Treat a surrounding vehicle as the focal actor for representation analysis.

The shared world model should produce meaningful local futures regardless of whether the actor is ego or surrounding.

## 19.6 Class Swap Test

Replace the correct class token with another class token while preserving state and trajectory.

The predicted local dynamics should change in a physically meaningful direction.

---

# 20. Evaluation Metrics

## 20.1 E2E Planning Metrics

Depending on the benchmark:

- ego trajectory ADE/FDE
- collision rate
- drivable-area compliance
- route progress
- comfort
- time-to-collision
- closed-loop driving score
- success rate
- infraction score

## 20.2 Agent Motion Metrics

- agent ADE/FDE
- miss rate
- heading error
- class-wise ADE/FDE
- interaction-agent ADE/FDE

## 20.3 World-Model Metrics

- local future feature MSE
- cosine similarity
- dynamic-region feature error
- static-region feature error
- decoded occupancy IoU
- decoded actor-state error
- multi-horizon prediction error

## 20.4 Conditioning Metrics

### Action Sensitivity

\[
S_{action}
=
D
\left(
W(U,\tau^A),
W(U,\tau^B)
\right)
\]

### Correct-Condition Preference

Compare target error under correct and shuffled trajectories:

\[
\Delta_{cond}
=
D
\left(
W(U,\tau^{shuffled}),U^*
\right)
-
D
\left(
W(U,\tau^{correct}),U^*
\right)
\]

A positive value indicates that the model uses the correct trajectory condition.

### Agent-Frame Consistency

Apply equivalent global transformations to a scene and evaluate consistency after canonicalization.

## 20.5 Efficiency Metrics

- parameter count
- FLOPs
- latency
- memory usage
- number of explicit actors
- tokens per actor
- world-model overhead over the base planner

---

# 21. Scenario-Level Analysis

Performance should be divided by interaction type.

Recommended categories:

- car following
- cut-in
- lane change
- merge
- unprotected turn
- intersection crossing
- yielding
- pedestrian crossing
- cyclist interaction
- parked-vehicle avoidance
- dense traffic
- low-interaction cruising

Expected hypothesis:

- Minor improvement in low-interaction scenes
- Larger improvement in interactive and conflict-heavy scenes

---

# 22. Dataset Requirements

The dataset should provide or allow construction of:

- multi-camera image sequences
- calibrated BEV transformation
- ego state
- navigation route or command
- actor class
- persistent actor ID
- current and future 3D boxes
- actor heading and velocity
- future visibility or validity
- ego future trajectory

Useful dataset properties:

- rich interaction scenes
- pedestrians and cyclists
- closed-loop evaluation if possible
- reliable instance tracking

Initial implementation should use GT instance IDs and GT future actor poses for world-model target construction.

---

# 23. Implementation Priorities

## Priority 1. Coordinate Validation

Before training:

- visualize global BEV
- visualize local BEV crop
- verify actor is at the center
- verify heading canonicalization
- verify ego appears at the correct relative position
- verify current and future local crops correspond to the same actor
- verify trajectory transforms

## Priority 2. Oracle World Model

Use GT boxes and GT trajectories.

Target result:

- outperform static-copy baseline
- lower error with correct trajectories than shuffled trajectories

## Priority 3. Predicted Trajectory Conditioning

Measure the GT-to-prediction performance gap.

## Priority 4. Class-Conditioned Shared Model

Compare against fully shared and per-class separate models.

## Priority 5. Ego Planning Integration

Verify that future features improve E2E planning rather than only latent prediction.

---

# 24. Main Risks and Mitigations

## Risk 1. Static Copy Shortcut

### Problem

Canonicalized local BEV contains large static regions.

### Mitigation

- multi-horizon prediction
- dynamic-region weighting
- trajectory shuffle test
- static-copy baseline
- occupancy-change auxiliary target

## Risk 2. Local BEV Becomes Motion Forecasting Only

### Problem

The learned representation may contain little beyond actor position.

### Mitigation

- include nearby occupancy and lane context
- compare against trajectory-only auxiliary supervision
- decode occupancy and interaction state from future latent
- analyze conflict-heavy scenarios

## Risk 3. Heterogeneous Actor Dynamics

### Design Decision

Use:

\[
\boxed{
\text{Shared Interaction Backbone}
+
\text{Class-Conditioned Dynamics Adapter}
}
\]

This is included in the main model rather than treated only as a possible fix.

## Risk 4. Global BEV Boundary

### Mitigation

- explicit actor range below global BEV range
- top-\(K\) relevant actors
- validity masks
- report valid crop ratio

## Risk 5. Coordinate Alignment Error

### Mitigation

- unit tests with synthetic positions
- round-trip transform test
- visual overlay of transformed trajectories
- separate current and future actor poses
- verify future teacher frame carefully

## Risk 6. Future Leakage

### Mitigation

- GT trajectory only for pretraining
- scheduled trajectory conditioning
- final inference and evaluation with predicted trajectories only

## Risk 7. Unstable Actor Identity

### Mitigation

- GT IDs initially
- persistent tracking queries later
- future validity masks
- no nearest-neighbor matching in the first version

## Risk 8. World Prediction Does Not Improve Planning

### Mitigation

Compare:

- auxiliary world loss only
- agent trajectory feature to planner
- future world feature to planner
- trajectory + future world feature

## Risk 9. Multimodal Future

### Current Decision

Exclude explicit multimodal world hypotheses from the initial version.

### Planned Extension

- multi-mode motion decoder
- latent intent
- multiple local future worlds
- risk-aware aggregation

## Risk 10. Computation

### Mitigation

- ego + top 8 actors
- 8–32 tokens per actor
- low-depth shared transformer
- parallel multi-horizon prediction
- no full global BEV replication per actor

---

# 25. Expected Main Results Table

## Main E2E Result

| Method | World Representation | Agent Conditioning | Class Dynamics | Future Used by Planner | Driving Score | Collision | Progress |
|---|---|---|---|---|---:|---:|---:|
| Base E2E | None | No | No | No |  |  |  |
| Ego-only WM | Global BEV | Ego only | No | Optional |  |  |  |
| Joint Global WM | Global BEV | Ego + agents | Shared | Yes |  |  |  |
| Agent-Centric WM | Local BEV | Ego + agents | Fully shared | Yes |  |  |  |
| Full Model | Local BEV | Ego + agents | Class-conditioned | Yes |  |  |  |

## World-Model Result

| Method | Local Feature Error ↓ | Dynamic Error ↓ | Correct-vs-Shuffled Gap ↑ | Occupancy IoU ↑ |
|---|---:|---:|---:|---:|
| Static Copy |  |  |  |  |
| Ego-Only |  |  |  |  |
| Joint Global |  |  |  |  |
| Agent-Centric Shared |  |  |  |  |
| Full Class-Conditioned |  |  |  |  |

## Class-Wise Analysis

| Method | Vehicle ADE ↓ | Pedestrian ADE ↓ | Cyclist ADE ↓ | Interaction Collision ↓ |
|---|---:|---:|---:|---:|
| No Class Condition |  |  |  |  |
| Class Token |  |  |  |  |
| Class Adapter |  |  |  |  |
| Full Model |  |  |  |  |

---

# 26. Expected Claims

The paper should only make claims supported by the experiments.

Potential final claims:

1. **Joint actor conditioning** predicts future BEV states more accurately than ego-only world modeling.
2. **Agent-centric canonicalization** improves local interaction modeling over global ego-centric prediction.
3. A **shared interaction backbone with class-conditioned dynamics adapters** outperforms both fully shared and fully separate actor models.
4. Agent-wise future world features provide additional planning value beyond direct trajectory prediction.
5. Improvements are concentrated in interactive scenarios such as merging, yielding, and crossing.

---

# 27. Recommended Paper Framing

### One-Line Thesis

> A driving world model should predict how the local world evolves around every traffic participant, not only how an ego-centered scene evolves under the ego plan.

### Method Description

> We introduce a shared agent-centric BEV world model for E2E driving. The model canonicalizes the global ego-centric BEV into actor-local coordinate frames, conditions a shared interaction backbone on joint actor trajectories, adapts dynamics using class-conditioned modules, and uses the predicted local future worlds to refine the final ego trajectory.

### Main Contributions

1. **Agent-Centric BEV World Modeling**  
   A coordinate-canonicalized local BEV world is constructed for ego and surrounding actors.

2. **Shared Class-Conditioned Transition**  
   Traffic interaction knowledge is shared across actors while class-specific dynamics are handled by lightweight adapters.

3. **Joint Motion-Conditioned Future Prediction**  
   Each actor-local future is predicted from the relative motion plans of all relevant actors.

4. **Future-Aware E2E Planning**  
   Predicted actor-wise future worlds are aggregated to refine the final ego trajectory.

---

# 28. Recommended Initial Configuration

| Component | Initial Setting |
|---|---|
| Global BEV range | \(100 \times 100\) m |
| Local BEV range | \(60 \times 20\) m |
| Global resolution | baseline setting |
| Local source resolution | 0.5 m/cell |
| Local WM tokens | 16 per actor |
| Explicit actors | ego + top 8 |
| History | 1–2 s |
| Planning horizon | 4 s |
| WM horizons | 1, 2, 4 s |
| Hidden dimension | 256 |
| Interaction layers | 3 |
| Attention heads | 8 |
| Class adapters | vehicle / pedestrian / cyclist |
| Initial world condition | GT trajectories |
| Final world condition | predicted trajectories |
| Future uncertainty | deterministic first version |
| Future teacher | frozen or EMA BEV encoder |

---

# 29. Minimum Success Criteria

Before proceeding to the full paper, the model should satisfy all four criteria.

1. **World prediction validity**

\[
Error_{full}
<
Error_{static-copy}
\]

2. **Trajectory conditioning validity**

\[
Error_{correct\ trajectory}
<
Error_{shuffled\ trajectory}
\]

3. **Agent-centric benefit**

\[
Performance_{agent-centric}
>
Performance_{joint-global}
\]

4. **Planning benefit**

\[
DrivingScore_{future-refiner}
>
DrivingScore_{trajectory-only}
\]

If criteria 1–2 fail, the world model is not learning action-conditioned dynamics.  
If criterion 3 fails, agent-centric decomposition is not justified.  
If criterion 4 fails, the representation may be useful for prediction but not for E2E planning.

---

# 30. Development Checklist

## Geometry

- [ ] Implement metric-to-BEV coordinate conversion
- [ ] Implement actor-local affine grid
- [ ] Implement rotated `grid_sample`
- [ ] Implement ego-to-agent trajectory transform
- [ ] Implement pairwise relative relation features
- [ ] Add synthetic geometry unit tests
- [ ] Visualize current and future local crops

## Data

- [ ] Load persistent actor IDs
- [ ] Load future actor poses
- [ ] Build future validity masks
- [ ] Build class labels
- [ ] Build actor selection score
- [ ] Store future teacher BEV features if offline caching is needed

## Model

- [ ] Build unified actor query
- [ ] Build joint motion decoder
- [ ] Build local BEV tokenizer
- [ ] Build shared interaction backbone
- [ ] Build class-conditioned adapters
- [ ] Build multi-horizon world heads
- [ ] Build future aggregator
- [ ] Build ego residual refiner

## Training

- [ ] Train base E2E model
- [ ] Train oracle world model
- [ ] Add static-copy comparison
- [ ] Add trajectory shuffle diagnostic
- [ ] Add scheduled conditioning
- [ ] Train future refiner
- [ ] Jointly fine-tune

## Experiments

- [ ] Run main baseline table
- [ ] Run coordinate ablation
- [ ] Run class adapter ablation
- [ ] Run local range ablation
- [ ] Run actor count ablation
- [ ] Run trajectory conditioning ablation
- [ ] Run planner integration ablation
- [ ] Run class-wise analysis
- [ ] Run interaction scenario analysis
- [ ] Measure latency and memory

---

# 31. Final Proposed Model

\[
\boxed{
\begin{aligned}
B_t,Q_t
&\rightarrow
\left\{
\hat{\tau}_i^0
\right\}_{i=0}^{N}
\\
B_t,T_{ego\rightarrow i}
&\rightarrow
U_{i,t}
\\
\left\{
\hat{\tau}_j^0
\right\}
&\rightarrow
\left\{
\hat{\tau}_j^{(i)}
\right\}
\\
U_{i,t},
\left\{
\hat{\tau}_j^{(i)}
\right\},
e_{c_i}
&\rightarrow
\hat{U}_{i,t+h}
\\
\left\{
\hat{U}_{i,t+h}
\right\}
&\rightarrow
\hat{\tau}_{ego}^{final}
\end{aligned}
}
\]

The core methodological identity is:

\[
\boxed{
\text{Shared Interaction Dynamics}
+
\text{Class-Conditioned Actor Dynamics}
+
\text{Agent-Centric BEV Canonicalization}
}
\]
