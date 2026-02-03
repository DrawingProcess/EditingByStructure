# Appearance Preservation Strategies for Scene Graph Editing

## 🥇 Priority 1: Object-Masked Latent / Feature (Strongly Recommended)

This approach is the cleanest and the easiest to justify conceptually.

### Core Idea

After Move & Act, we store the object-region latent as an appearance anchor. During InteractDiffusion denoising, this anchor is reused to stabilize object appearance within the corresponding region.

#### Stored After Move & Act

* Object-region latent:
  [ z^{obj}_{35} ]
* Object mask (M_{obj})

---

### Method A: Latent Blending

[
z^{obj}*t = \lambda(t) \cdot z^{obj}*{35} + (1-\lambda(t)) \cdot z^{obj}_t
]

* Applied only inside the object mask
* Schedule for ( \lambda(t) ):

  * Early steps: ( \lambda(t) \uparrow )
  * Late steps: ( \lambda(t) \downarrow )

👉 This can be interpreted as an object-level extension of background preserving.

---

### Method B: Latent Consistency Loss (More Paper-Friendly)

[
\mathcal{L}_{obj} = | z^{obj}*t - z^{obj}*{35} |
]

* Applied only within the object mask
* Can be interpreted as an energy-based constraint in a training-free setting

#### Advantages

* The latent itself is the primary carrier of appearance
* Preserves color, texture, and overall visual style even after noise transfer
* Much more direct and stable than manipulating K/V features

---

## 🥈 Priority 2: Query (Q) Reuse / Mixing

### Key Insight

Queries directly reflect the current image state in diffusion models and are highly sensitive to appearance drift.

#### Implementation

* Store cross-attention queries at step 35:
  [ Q_{35} ]

* Apply query mixing during InteractDiffusion:

[
Q_t = \alpha(t) Q_{35} + (1-\alpha(t)) Q_t
]

* Applied only within the object mask

#### Effects

* Stabilizes object shape and color
* Relation attention remains functional

📌 More appearance-friendly than K/V manipulation

---

## 🥉 Priority 3: Self-Attention Value (V) Features

* Values contain rich appearance information
* However, overly strong usage may lead to copy-paste artifacts and texture repetition

#### Recommended Usage

* Early denoising steps only
* Object-masked regions
* Soft blending rather than hard replacement

---

## Summary (One Sentence)

> Noise transfer succeeds, but appearance drift occurs when no module explicitly takes responsibility for preserving the appearance carrier.

As a result, the model preserves object positions while re-sampling object appearance.
