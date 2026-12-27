import os
import csv
import json
import numpy as np
import tensorflow as tf
from collections import Counter, defaultdict
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (Input, Conv2D, BatchNormalization, MaxPooling2D,
                                     GlobalAveragePooling2D, GlobalAveragePooling1D,
                                     TimeDistributed, Dense, Dropout, Layer,
                                     concatenate, MultiHeadAttention)
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             roc_auc_score, average_precision_score,
                             brier_score_loss, roc_curve, precision_recall_curve)

# ==========================================
# CONFIG
# ==========================================
# v3.5 fixes over v3.4:
#   R. save_fold_results now stores video-level sample_ids separately from subject_ids
#      so that individual misclassified videos can be inspected later.            (FIX-1)
#   S. Feature-importance plot now SKIPS entirely (no random fallback) when the
#      projection weights cannot be averaged. Prevents misleading random plots.   (FIX-2)

DATASET_PATH      = "Feature Analysis"
SUBJECT_MAP_PATH  = "subject_map.csv"
IMG_SIZE          = (64, 64)
GLOBAL_SIZE       = (128, 128)
EPOCHS            = 150
BATCH_SIZE        = 4
SEEDS             = [42, 123, 456]
FREEZE_EPOCHS     = 30
INNER_VAL_FRAC    = 0.15
N_CV_REPETITIONS  = 3
OUTER_CV_SEEDS    = [42, 123, 456]

FEATURES = [
    "AU01", "AU02", "AU04", "AU05", "AU06", "AU07", "AU45",
    "AU09", "AU10", "AU12", "AU14", "AU15", "AU20", "AU23",
    "AU24", "AU25", "AU26", "AU17"
]
SEQUENCE_LENGTH = len(FEATURES)

ABLATION_MODE     = os.environ.get("ABLATION_MODE", "full").strip().lower()
PROTOTYPE_ROUTING = os.environ.get("PROTOTYPE_ROUTING", "pd_healthy").strip().lower()
RUN_TAG           = f"{ABLATION_MODE}_{PROTOTYPE_ROUTING}"


# ==========================================
# ABLATION / ROUTING
# ==========================================
def apply_ablation(emb_healthy, emb_parkinson, mode):
    valid_modes = {"full", "random_fixed", "shuffled_text", "identical_prototypes"}
    if mode not in valid_modes:
        raise ValueError(f"Unknown ABLATION_MODE '{mode}'. Choose one of: {sorted(valid_modes)}")

    if mode == "full":
        return emb_healthy, emb_parkinson

    if mode == "random_fixed":
        rng = np.random.RandomState(0)
        rand_h  = rng.randn(*emb_healthy.shape).astype(np.float32)
        rand_pd = rng.randn(*emb_parkinson.shape).astype(np.float32)
        rand_h  /= np.linalg.norm(rand_h,  axis=-1, keepdims=True) + 1e-8
        rand_pd /= np.linalg.norm(rand_pd, axis=-1, keepdims=True) + 1e-8
        print("  Ablation: random FIXED prototypes (frozen, not gradient-updated)")
        return rand_h, rand_pd

    if mode == "shuffled_text":
        rng = np.random.RandomState(0)
        perm = rng.permutation(len(FEATURES))
        print(f"  Ablation: shuffled text -- AU-description permutation {perm.tolist()}")
        return emb_healthy[perm], emb_parkinson[perm]

    if mode == "identical_prototypes":
        print("  Ablation: identical prototypes -- Z_pd set equal to Z_h")
        return emb_healthy, emb_healthy.copy()

    raise AssertionError(f"Unhandled ABLATION_MODE: {mode}")


def resolve_prototype_routing(emb_healthy, emb_parkinson, routing):
    routing_map = {
        "pd_healthy":      (emb_parkinson, emb_healthy),
        "healthy_healthy": (emb_healthy, emb_healthy),
        "pd_pd":           (emb_parkinson, emb_parkinson),
        "both_both": (
            np.concatenate([emb_healthy, emb_parkinson], axis=-1),
            np.concatenate([emb_healthy, emb_parkinson], axis=-1),
        ),
    }
    if routing not in routing_map:
        raise ValueError(
            f"Unknown PROTOTYPE_ROUTING '{routing}'. Choose one of: {sorted(routing_map)}"
        )
    return routing_map[routing]


# ==========================================
# LOAD TEXT EMBEDDINGS
# ==========================================
def load_text_embeddings():
    try:
        emb_h  = np.load("text_embeddings_healthy.npy").astype(np.float32)
        emb_pd = np.load("text_embeddings_parkinson.npy").astype(np.float32)
        print(f"  ✅ Loaded dual embeddings: healthy {emb_h.shape}, parkinson {emb_pd.shape}")
        return emb_h, emb_pd
    except FileNotFoundError:
        pass
    try:
        emb = np.load("text_embeddings.npy").astype(np.float32)
        print("  ⚠️  Dual embeddings not found — using combined text_embeddings.npy for both.")
        return emb, emb
    except FileNotFoundError:
        print("  ⚠️  No text embeddings found — using zeros. Run the text pipeline first.")
        zeros = np.zeros((18, 512), dtype=np.float32)
        return zeros, zeros


# ==========================================
# CUSTOM LAYERS
# ==========================================
class DynamicGraphConv(Layer):
    def __init__(self, channels, **kwargs):
        super().__init__(**kwargs)
        self.channels = channels

    def build(self, input_shape):
        self.W = Dense(self.channels)
        super().build(input_shape)

    def call(self, U):
        U_norm = tf.math.l2_normalize(U, axis=-1)
        A = tf.nn.softmax(tf.matmul(U_norm, U_norm, transpose_b=True) * 5.0, axis=-1)
        return tf.nn.relu(U + self.W(tf.matmul(A, U)))

    def get_config(self):
        cfg = super().get_config(); cfg["channels"] = self.channels; return cfg


class DDCA(Layer):
    def __init__(self, dim, **kwargs):
        super().__init__(**kwargs)
        self.dim = dim

    def build(self, input_shape):
        self.mha_u_z = MultiHeadAttention(num_heads=4, key_dim=self.dim)
        self.mha_z_u = MultiHeadAttention(num_heads=4, key_dim=self.dim)
        super().build(input_shape)

    def call(self, inputs):
        U, Z    = inputs
        U_prime = self.mha_u_z(query=U, value=Z, key=Z)
        Z_prime = self.mha_z_u(query=Z, value=U, key=U)
        return U_prime + Z_prime

    def get_config(self):
        cfg = super().get_config(); cfg["dim"] = self.dim; return cfg


class CDCA(Layer):
    def __init__(self, dim, **kwargs):
        super().__init__(**kwargs)
        self.dim = dim

    def build(self, input_shape):
        self.mha = MultiHeadAttention(num_heads=4, key_dim=self.dim)
        super().build(input_shape)

    def call(self, inputs):
        G_expanded, Z = inputs
        return self.mha(query=G_expanded, value=Z, key=Z)

    def get_config(self):
        cfg = super().get_config(); cfg["dim"] = self.dim; return cfg


# ==========================================
# SUBJECT MAP — LOAD + AUDIT
# ==========================================
def load_subject_map(path=SUBJECT_MAP_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"No subject metadata file found at '{path}'. "
            "Leak-safe CV requires a subject-to-video mapping. "
            "Create a CSV with columns: video_name,subject_id and place it next to this script."
        )

    with open(path, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"Subject map '{path}' is empty or missing a header row.")

        normalized = [name.strip().lower() for name in reader.fieldnames]
        if 'video_name' in normalized:
            video_key = reader.fieldnames[normalized.index('video_name')]
        elif 'sample_name' in normalized:
            video_key = reader.fieldnames[normalized.index('sample_name')]
        elif 'filename' in normalized:
            video_key = reader.fieldnames[normalized.index('filename')]
        else:
            raise ValueError(
                f"Subject map '{path}' must contain one of: video_name, sample_name, or filename. "
                f"Found columns: {reader.fieldnames}"
            )

        if 'subject_id' not in normalized:
            raise ValueError(f"Subject map '{path}' must include a 'subject_id' column.")

        subject_id_key = next(name for name in reader.fieldnames
                              if name.strip().lower() == 'subject_id')

        mapping = {}
        duplicate_names = set()
        for row in reader:
            sample_name = (row.get(video_key) or '').strip()
            subject_id  = str(row.get(subject_id_key) or '').strip()
            if not sample_name or not subject_id:
                continue
            if sample_name in mapping:
                duplicate_names.add(sample_name)
            mapping[sample_name] = subject_id

    if not mapping:
        raise ValueError(f"Subject map '{path}' has no valid rows.")
    if duplicate_names:
        raise ValueError(
            f"Subject map '{path}' contains duplicate video names: "
            f"{sorted(duplicate_names)[:5]}. Each video must have exactly one subject ID."
        )
    return mapping


def audit_subject_map(subject_map, sample_ids=None, labels=None):
    counts = Counter(subject_map.values())
    n_samples  = len(subject_map)
    n_subjects = len(counts)

    print("\n  ── subject_map audit ─────────────────────────────")
    print(f"    samples  : {n_samples}")
    print(f"    subjects : {n_subjects}")
    print(f"    group-size distribution: "
          f"{dict(sorted(Counter(counts.values()).items()))}  "
          f"(size -> #subjects with that size)")

    if sample_ids is not None and labels is not None:
        subj_to_labels = defaultdict(set)
        for sid, lab in zip(sample_ids, labels):
            subj_to_labels[sid].add(int(lab))

        pure_pd, pure_hc, mixed = [], [], []
        for sid, labs in subj_to_labels.items():
            if labs == {1}:   pure_pd.append(sid)
            elif labs == {0}: pure_hc.append(sid)
            else:             mixed.append(sid)

        print(f"    subjects with only PD labels : {len(pure_pd)}")
        print(f"    subjects with only HC labels : {len(pure_hc)}")
        print(f"    subjects with mixed labels   : {len(mixed)}"
              + ("  ⚠️  (mixed-label subjects will confuse stratified grouping)"
                 if mixed else ""))

    if n_subjects == n_samples:
        raise ValueError(
            "audit_subject_map: every sample has a unique subject_id. "
            "Real patient-level IDs are required; video IDs cannot provide "
            "subject-independent cross-validation."
        )
    if n_subjects < 2:
        raise ValueError("audit_subject_map: fewer than 2 subject groups; grouped CV is impossible.")

    largest = max(counts.values())
    if largest > 0.5 * n_samples:
        print(f"    ⚠️  WARNING: one subject covers {largest}/{n_samples} samples. "
              "Check whether subject_id really is a patient ID, not a session ID.")
    if n_subjects < 5:
        print(f"    ⚠️  WARNING: only {n_subjects} subjects. "
              "Grouped CV with so few subjects is statistically fragile.")
    print("  ──────────────────────────────────────────────────\n")


# ==========================================
# DATA LOADING — NO AUGMENTATION
# ==========================================
def load_hybrid_data():
    X_loc, X_glob, y, sample_ids, subject_ids = [], [], [], [], []
    global_dir = os.path.join(DATASET_PATH, "GLOBAL")
    h_samples = sorted([f for f in os.listdir(os.path.join(global_dir, "healthy"))
                        if f.endswith('.png')])
    p_samples = sorted([f for f in os.listdir(os.path.join(global_dir, "parkinson"))
                        if f.endswith('.png')])

    subject_map = load_subject_map()

    skipped_missing_au       = []
    skipped_missing_global   = []
    skipped_no_subject_map   = []
    n_loaded_per_class       = {0: 0, 1: 0}

    for samples, val, name in [(h_samples, 0, "healthy"), (p_samples, 1, "parkinson")]:
        for sample in samples:
            sample_id  = os.path.splitext(sample)[0]
            subject_id = subject_map.get(sample_id)
            if subject_id is None:
                subject_id = subject_map.get(sample)
            if subject_id is None:
                skipped_no_subject_map.append(f"{name}/{sample}")
                continue

            seq, missing_au = [], False
            for f in FEATURES:
                p = os.path.join(DATASET_PATH, f, name, sample)
                if not os.path.exists(p):
                    missing_au = True
                    break
                seq.append(img_to_array(load_img(p, target_size=IMG_SIZE)) / 255.0)

            if missing_au:
                skipped_missing_au.append(f"{name}/{sample}")
                continue

            gp = os.path.join(global_dir, name, sample)
            if not os.path.exists(gp):
                skipped_missing_global.append(f"{name}/{sample}")
                continue

            X_loc.append(np.array(seq))
            X_glob.append(img_to_array(load_img(gp, target_size=GLOBAL_SIZE)) / 255.0)
            y.append(val)
            sample_ids.append(sample_id)
            subject_ids.append(subject_id)
            n_loaded_per_class[val] += 1

    X_loc       = np.array(X_loc, dtype=np.float32)
    X_glob      = np.array(X_glob, dtype=np.float32)
    y           = np.array(y, dtype=np.int32)
    sample_ids  = np.array(sample_ids)
    subject_ids = np.array(subject_ids)

    print("\n  ── dataset loading report ────────────────────────")
    print(f"    loaded (healthy)  : {n_loaded_per_class[0]}")
    print(f"    loaded (parkinson): {n_loaded_per_class[1]}")
    print(f"    loaded (total)    : {len(y)}")
    print(f"    skipped (missing AU patches)     : {len(skipped_missing_au)}")
    print(f"    skipped (missing global patch)   : {len(skipped_missing_global)}")
    print(f"    skipped (no subject_map entry)   : {len(skipped_no_subject_map)}")
    if skipped_missing_au[:5]:
        print(f"      e.g. missing-AU first 5: {skipped_missing_au[:5]}")
    if skipped_missing_global[:5]:
        print(f"      e.g. missing-global first 5: {skipped_missing_global[:5]}")
    if skipped_no_subject_map[:5]:
        print(f"      e.g. no-subject-map first 5: {skipped_no_subject_map[:5]}")
    print("  ──────────────────────────────────────────────────\n")

    audit_subject_map(subject_map, sample_ids=sample_ids, labels=y)

    label_to_samples = {}
    for sid, label in zip(sample_ids, y):
        label_to_samples.setdefault(label, set()).add(sid)
    overlap = label_to_samples.get(0, set()) & label_to_samples.get(1, set())
    if overlap:
        raise ValueError(
            f"Sample leakage detected: same sample appears in both classes: "
            f"{sorted(list(overlap))[:10]}"
        )

    return X_loc, X_glob, y, sample_ids, subject_ids


def validate_no_data_leakage(sample_ids, labels, subject_ids=None):
    if len(np.unique(sample_ids)) != len(sample_ids):
        raise ValueError("Duplicate sample IDs detected in the dataset; train/validation could leak.")

    label_to_samples = {}
    for sid, label in zip(sample_ids, labels):
        label_to_samples.setdefault(int(label), set()).add(str(sid))

    overlap = label_to_samples.get(0, set()) & label_to_samples.get(1, set())
    if overlap:
        raise ValueError(f"Cross-label sample leakage detected: {sorted(list(overlap))[:10]}")

    if subject_ids is not None:
        n_groups = len(np.unique(subject_ids))
        if n_groups == len(subject_ids):
            raise ValueError(
                "Subject-aware CV is impossible because every sample has a unique subject ID."
            )
        if n_groups < 2:
            raise ValueError("Fewer than 2 subject groups; grouped CV is impossible.")
        print(f"  ✅ Leakage audit passed: {len(sample_ids)} samples, {n_groups} subject groups.")
    else:
        print(f"  ✅ Leakage audit passed: {len(sample_ids)} samples, "
              f"{len(np.unique(sample_ids))} unique sample IDs.")


# ==========================================
# MODEL ARCHITECTURE
# ==========================================
def build_cnn(inp_shape=(64, 64, 3)):
    inp = Input(shape=inp_shape)
    x = inp
    for filters in [16, 32, 64]:
        x = Conv2D(filters, (3, 3), activation='relu', padding='same')(x)
        x = BatchNormalization()(x)
        x = MaxPooling2D(2, 2)(x)
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.3)(x)
    return Model(inputs=inp, outputs=x)


def build_hybrid_model(emb_healthy, emb_parkinson, prototype_routing=PROTOTYPE_ROUTING):
    loc_in  = Input(shape=(SEQUENCE_LENGTH, 64, 64, 3), name="local_input")
    glob_in = Input(shape=(128, 128, 3),                name="global_input")

    U = TimeDistributed(build_cnn(inp_shape=(64, 64, 3)))(loc_in)
    U = BatchNormalization()(U)

    G          = build_cnn(inp_shape=(128, 128, 3))(glob_in)
    G_expanded = tf.keras.layers.RepeatVector(SEQUENCE_LENGTH)(G)

    def get_emb(emb_array):
        def fn(u_tensor):
            emb    = tf.constant(emb_array, dtype=tf.float32)
            b_size = tf.shape(u_tensor)[0]
            return tf.tile(tf.expand_dims(emb, 0), [b_size, 1, 1])
        return fn

    local_emb, global_emb = resolve_prototype_routing(
        emb_healthy, emb_parkinson, prototype_routing
    )
    Z_local  = tf.keras.layers.Lambda(get_emb(local_emb),  name="emb_local")(U)
    Z_global = tf.keras.layers.Lambda(get_emb(global_emb), name="emb_global")(U)

    Z_local_proj  = Dense(64, activation='relu', name="text_proj_local")(Z_local)
    Z_global_proj = Dense(64, activation='relu', name="text_proj_global")(Z_global)

    U_graph = DynamicGraphConv(64)(U)

    D = DDCA(64)([U, Z_local_proj])
    C = CDCA(64)([G_expanded, Z_global_proj])

    interact_fusion = Dense(64, activation='relu')(concatenate([D, C], axis=-1))

    x_vision = concatenate([
        GlobalAveragePooling1D()(interact_fusion),
        GlobalAveragePooling1D()(U_graph),
        G
    ])
    x_vision = BatchNormalization()(x_vision)
    x_vision = Dense(64, activation='relu')(x_vision)

    x   = Dense(64, activation='relu',
                kernel_regularizer=tf.keras.regularizers.l2(0.0001))(x_vision)
    x   = Dropout(0.4)(x)
    out = Dense(1, activation='sigmoid')(x)

    model = Model(inputs=[loc_in, glob_in], outputs=out)

    model.get_layer("text_proj_local").trainable  = False
    model.get_layer("text_proj_global").trainable = False

    model.compile(optimizer=tf.keras.optimizers.Adam(0.0001),
                  loss='binary_crossentropy', metrics=['accuracy'])
    return model


# ==========================================
# INNER VALIDATION SPLIT
# ==========================================
def make_inner_split(X_loc, X_glob, y, groups, train_idx,
                     val_frac=INNER_VAL_FRAC, seed=42):
    sub_Xl  = X_loc[train_idx]
    sub_Xg  = X_glob[train_idx]
    sub_y   = y[train_idx]
    sub_grp = groups[train_idx]

    n_subj = len(np.unique(sub_grp))
    if n_subj < 2:
        raise ValueError(
            f"make_inner_split: training fold contains only {n_subj} subject(s). "
            "Cannot create a subject-disjoint inner validation split."
        )

    preferred = max(2, int(round(1.0 / val_frac)))
    for n_splits in range(min(preferred, n_subj), 1, -1):
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        for itr_rel, iva_rel in sgkf.split(sub_Xl, sub_y, groups=sub_grp):
            if len(np.unique(sub_grp[iva_rel])) < 1:
                continue
            if len(np.unique(sub_y[iva_rel])) < 2:
                continue
            if len(np.unique(sub_y[itr_rel])) < 2:
                continue
            if n_splits != preferred:
                print(f"    ⚠️  make_inner_split: reduced n_splits to {n_splits} "
                      f"(train fold has only {n_subj} subjects).")
            return (sub_Xl[itr_rel], sub_Xg[itr_rel], sub_y[itr_rel],
                    sub_Xl[iva_rel], sub_Xg[iva_rel], sub_y[iva_rel])

    raise ValueError(
        "make_inner_split: could not find any subject-disjoint split with both "
        "classes present in inner-train and inner-val."
    )


# ==========================================
# SCREENING-RELEVANT METRICS & CALIBRATION
# ==========================================
def expected_calibration_error(y_true, y_prob, n_bins=10):
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    bins   = np.linspace(0.0, 1.0, n_bins + 1)
    ece    = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == 0:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >  lo) & (y_prob <= hi)
        if mask.sum() == 0:
            continue
        acc  = np.mean(y_true[mask] == (y_prob[mask] > 0.5).astype(int))
        conf = np.mean(y_prob[mask])
        ece += (mask.sum() / len(y_true)) * abs(acc - conf)
    return float(ece)


def bootstrap_ci_rows(y_true, y_prob, metric_fn, n_boot=2000, alpha=0.05, seed=0):
    y_true = np.asarray(y_true); y_prob = np.asarray(y_prob)
    point  = metric_fn(y_true, y_prob)
    rng    = np.random.RandomState(seed); n = len(y_true)
    stats  = []
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        try:
            stats.append(metric_fn(y_true[idx], y_prob[idx]))
        except Exception:
            continue
    if not stats:
        return float(point), float('nan'), float('nan')
    lo = float(np.percentile(stats, 100 * alpha / 2))
    hi = float(np.percentile(stats, 100 * (1 - alpha / 2)))
    return float(point), lo, hi


def bootstrap_ci_subjects(y_true, y_prob, subject_ids, metric_fn,
                          n_boot=2000, alpha=0.05, seed=0):
    y_true      = np.asarray(y_true)
    y_prob      = np.asarray(y_prob)
    subject_ids = np.asarray(subject_ids)

    point = metric_fn(y_true, y_prob)
    unique_subj = np.unique(subject_ids)
    subj_to_idx = {s: np.where(subject_ids == s)[0] for s in unique_subj}

    rng   = np.random.RandomState(seed)
    stats = []
    for _ in range(n_boot):
        sample_subj = rng.choice(unique_subj, size=len(unique_subj), replace=True)
        idx = np.concatenate([subj_to_idx[s] for s in sample_subj])
        if len(np.unique(y_true[idx])) < 2:
            continue
        try:
            stats.append(metric_fn(y_true[idx], y_prob[idx]))
        except Exception:
            continue
    if not stats:
        return float(point), float('nan'), float('nan')
    lo = float(np.percentile(stats, 100 * alpha / 2))
    hi = float(np.percentile(stats, 100 * (1 - alpha / 2)))
    return float(point), lo, hi


def acc_metric(y_true, y_prob):
    return float(np.mean((np.asarray(y_prob) > 0.5).astype(int) == np.asarray(y_true)))


def sensitivity_specificity(y_true, y_pred):
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))
    sens = tp / (tp + fn) if (tp + fn) else float('nan')
    spec = tn / (tn + fp) if (tn + fp) else float('nan')
    return sens, spec, (tp, tn, fp, fn)


def aggregate_oof_predictions(sample_ids, subject_ids, y_true, y_prob):
    """Average repeated outer-CV predictions into one result per video."""
    sample_ids = np.asarray(sample_ids)
    subject_ids = np.asarray(subject_ids)
    y_true = np.asarray(y_true, dtype=np.int32)
    y_prob = np.asarray(y_prob, dtype=np.float64)

    if not (len(sample_ids) == len(subject_ids) == len(y_true) == len(y_prob)):
        raise ValueError("aggregate_oof_predictions: input arrays must be aligned.")

    order = []
    grouped = {}
    for index, sample_id in enumerate(sample_ids):
        key = str(sample_id)
        if key not in grouped:
            grouped[key] = []
            order.append(key)
        grouped[key].append(index)

    aggregated_subjects = []
    aggregated_true = []
    aggregated_prob = []
    for sample_id in order:
        indices = grouped[sample_id]
        sample_subjects = np.unique(subject_ids[indices])
        sample_labels = np.unique(y_true[indices])
        if len(sample_subjects) != 1 or len(sample_labels) != 1:
            raise ValueError(
                f"Inconsistent repeated OOF metadata for sample '{sample_id}'."
            )
        aggregated_subjects.append(sample_subjects[0])
        aggregated_true.append(sample_labels[0])
        aggregated_prob.append(np.mean(y_prob[indices]))

    aggregated_prob = np.asarray(aggregated_prob, dtype=np.float64)
    return (
        np.asarray(order),
        np.asarray(aggregated_subjects),
        np.asarray(aggregated_true, dtype=np.int32),
        aggregated_prob,
        (aggregated_prob > 0.5).astype(np.int32),
    )


# ==========================================
# PERSIST RESULTS
# ==========================================
# FIX-1: sample_ids and subject_ids are now stored separately so that any
# misclassified video can be traced back to its filename and subject.
def save_fold_results(results, all_true, all_preds, all_probs,
                      sample_ids, subject_ids, tag,
                      rep_ids, fold_ids, aggregated):
    """
    Persist per-fold accuracies and per-video out-of-fold predictions.
    sample_ids  : list of video identifiers (one per OOF prediction)
    subject_ids : list of subject identifiers (aligned with sample_ids)
    """
    if len(sample_ids) != len(subject_ids):
        raise ValueError(
            f"save_fold_results: sample_ids ({len(sample_ids)}) and "
            f"subject_ids ({len(subject_ids)}) must be aligned."
        )
    if len(rep_ids) != len(sample_ids) or len(fold_ids) != len(sample_ids):
        raise ValueError(
            "save_fold_results: repetition and fold IDs must align with raw OOF rows."
        )
    if not (len(all_true) == len(all_preds) == len(all_probs) == len(sample_ids)):
        raise ValueError(
            "save_fold_results: all arrays must have identical length. "
            f"Got true={len(all_true)}, pred={len(all_preds)}, "
            f"prob={len(all_probs)}, sample={len(sample_ids)}."
        )

    np.save(f"fold_accs_{tag}.npy", np.array(results, dtype=np.float64))
    agg_sample_ids, agg_subject_ids, agg_true, agg_prob, agg_pred = aggregated
    np.savez_compressed(
        f"oof_preds_{tag}.npz",
        y_true       = np.asarray(all_true,    dtype=np.int32),
        y_pred       = np.asarray(all_preds,   dtype=np.int32),
        y_prob       = np.asarray(all_probs,   dtype=np.float64),
        sample_ids   = np.asarray(sample_ids),
        subject_ids  = np.asarray(subject_ids),
        rep_ids      = np.asarray(rep_ids,     dtype=np.int32),
        fold_ids     = np.asarray(fold_ids,    dtype=np.int32),
        agg_y_true   = np.asarray(agg_true,    dtype=np.int32),
        agg_y_pred   = np.asarray(agg_pred,    dtype=np.int32),
        agg_y_prob   = np.asarray(agg_prob,    dtype=np.float64),
        agg_samples  = np.asarray(agg_sample_ids),
        agg_subjects = np.asarray(agg_subject_ids),
    )
    with open(f"run_meta_{tag}.json", "w", encoding="utf-8") as f:
        json.dump({
            "ablation_mode":     ABLATION_MODE,
            "prototype_routing": PROTOTYPE_ROUTING,
            "outer_reps":        N_CV_REPETITIONS,
            "outer_seeds":       OUTER_CV_SEEDS,
            "inner_seeds":       SEEDS,
            "freeze_epochs":     FREEZE_EPOCHS,
            "epochs":            EPOCHS,
            "batch_size":        BATCH_SIZE,
            "inner_val_frac":    INNER_VAL_FRAC,
            "n_folds_total":     len(results),
            "raw_oof_rows":      len(all_true),
            "aggregated_oof_rows": len(agg_true),
            "per_fold_accs":     [float(r) for r in results],
        }, f, indent=2)
    print(f"  ✅ Saved fold_accs_{tag}.npy, oof_preds_{tag}.npz, run_meta_{tag}.json")


# ==========================================
# CHART PLOTTING
# ==========================================
def plot_results(results, all_histories, proj_kernels, mean_acc,
                 std_acc, tag=""):

    def clean_ax(ax):
        for spine in ['top', 'right']:
            ax.spines[spine].set_visible(False)
        ax.spines['left'].set_color('#cccccc')
        ax.spines['bottom'].set_color('#cccccc')
        ax.tick_params(length=0)
        ax.grid(color='#cccccc', linewidth=0.6, zorder=0)
        ax.set_axisbelow(True)

    # ── 1. Per-fold accuracy ─────────────────────────────────────
    mean  = np.mean(results)
    std   = np.std(results)
    labels = [f'R{r+1}F{f+1}'
              for r in range(N_CV_REPETITIONS)
              for f in range(len(results) // N_CV_REPETITIONS)]
    colors      = ['#AFA9EC' if r >= mean else '#F0997B' for r in results]
    edge_colors = ['#534AB7' if r >= mean else '#993C1D' for r in results]

    fig, ax = plt.subplots(figsize=(max(8, 0.7 * len(labels) + 3), 5.5))
    bars = ax.bar(labels, results, width=0.6,
                  color=colors, edgecolor=edge_colors,
                  linewidth=1.2, zorder=3)
    ax.axhline(mean, color='#D85A30', linewidth=2, linestyle='--', zorder=4)
    ax.axhspan(mean - std, mean + std, alpha=0.08, color='#D85A30')
    se = std / np.sqrt(len(results))
    ax.axhline(mean + 1.96 * se, color='#D85A30', linestyle=':',
               linewidth=1.2, alpha=0.8, zorder=4)
    ax.axhline(mean - 1.96 * se, color='#D85A30', linestyle=':',
               linewidth=1.2, alpha=0.8, zorder=4)
    for bar, val in zip(bars, results):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.015,
                f'{val:.3f}', ha='center', va='bottom',
                fontsize=8.5, fontweight='bold',
                color='#3C3489' if val >= mean else '#712B13')
    ax.set_ylim(max(0.0, min(results) - 0.15), 1.02)
    ax.set_ylabel('Accuracy', fontsize=12)
    ax.set_title(f'CV fold accuracy — Fusion v3 / No Augmentation\n'
                 f'({N_CV_REPETITIONS} repetitions × {len(results)//N_CV_REPETITIONS} folds)',
                 fontsize=13, fontweight='bold', pad=14)
    clean_ax(ax)
    p_above = mpatches.Patch(color='#AFA9EC', label='Above mean')
    p_below = mpatches.Patch(color='#F0997B', label='Below mean')
    p_mean  = plt.Line2D([0], [0], color='#D85A30', linewidth=2,
                          linestyle='--', label=f'Mean = {mean:.4f}')
    p_sd    = mpatches.Patch(color='#D85A30', alpha=0.15,
                              label=f'±1 SD ({std:.4f})')
    p_ci    = plt.Line2D([0], [0], color='#D85A30', linewidth=1.2,
                          linestyle=':', label='95% CI of mean')
    ax.legend(handles=[p_above, p_below, p_mean, p_sd, p_ci],
              fontsize=10, frameon=False, loc='lower right')
    fig.text(0.5, -0.02,
             f'Mean CV accuracy: {mean:.4f}   |   SD across reps×folds: {std:.4f}   |   '
             f'n = {len(results)} folds',
             ha='center', fontsize=10, color='#5F5E5A')
    plt.tight_layout()
    plt.savefig(f'fusion_v3_noAug_fold_accuracy{tag}.png', dpi=150,
                bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  ✅ Saved: fusion_v3_noAug_fold_accuracy{tag}.png")

    # ── 2 & 3. Accuracy + Loss curves ────────────────────────────
    def avg_metric(key):
        arrays = [np.array(h[key]) for h in all_histories if key in h]
        if not arrays:
            return np.array([]), np.array([])
        max_len = max(len(a) for a in arrays)
        padded  = [np.pad(a, (0, max_len - len(a)), mode='edge') for a in arrays]
        return np.mean(padded, axis=0), np.std(padded, axis=0)

    acc_mean, _ = avg_metric('accuracy')
    ep_range = None if acc_mean.size == 0 else np.arange(1, len(acc_mean) + 1)

    if ep_range is not None:
        for metric, val_metric, ylabel, title, fname in [
            ('accuracy', 'val_accuracy',
             'Accuracy',
             'Training vs validation accuracy — Fusion v3 / No Augmentation',
             f'fusion_v3_noAug_accuracy_curve{tag}.png'),
            ('loss', 'val_loss',
             'Binary cross-entropy loss',
             'Training vs validation loss — Fusion v3 / No Augmentation',
             f'fusion_v3_noAug_loss_curve{tag}.png'),
        ]:
            tr_mean, tr_std = avg_metric(metric)
            vl_mean, vl_std = avg_metric(val_metric)

            fig, ax = plt.subplots(figsize=(9.5, 5.5))
            ax.plot(ep_range, tr_mean, color='#7F77DD', linewidth=2.2,
                    label=f'Training {metric}', zorder=3)
            ax.fill_between(ep_range, tr_mean - tr_std, tr_mean + tr_std,
                            alpha=0.10, color='#7F77DD')
            ax.plot(ep_range, vl_mean, color='#D85A30', linewidth=2.2,
                    linestyle='--', label=f'Validation {metric}', zorder=3)
            ax.fill_between(ep_range, vl_mean - vl_std, vl_mean + vl_std,
                            alpha=0.08, color='#D85A30')

            if FREEZE_EPOCHS < len(ep_range):
                ax.axvline(FREEZE_EPOCHS, color='#1D9E75', linewidth=1.8,
                           linestyle=':', zorder=4)
                y_top = ax.get_ylim()[1]
                ax.text(FREEZE_EPOCHS + 0.5, y_top * 0.97,
                        f'Phase 2\n(epoch {FREEZE_EPOCHS})',
                        fontsize=8.5, color='#0F6E56', va='top')

            ax.set_xlim(1, len(ep_range))
            ax.set_xlabel('Epoch', fontsize=12)
            ax.set_ylabel(ylabel, fontsize=12)
            ax.set_title(title, fontsize=13, fontweight='bold', pad=14)
            clean_ax(ax)
            ax.legend(fontsize=11, frameon=False, loc='upper right')
            fig.text(0.5, -0.02,
                     f'Shaded band = ±1 SD across folds & seeds   |   '
                     f'Dotted line = Phase 2 unfreeze (epoch {FREEZE_EPOCHS})   |   '
                     f'Early stopping patience = 35',
                     ha='center', fontsize=9, color='#5F5E5A')
            plt.tight_layout()
            plt.savefig(fname, dpi=150, bbox_inches='tight', facecolor='white')
            plt.close()
            print(f"  ✅ Saved: {fname}")

    # ── 4. Feature importance ────────────────────────────────────
    # FIX-2: never fall back to random importances. If the projection kernels
    # cannot be averaged, skip the plot entirely rather than mislead the reader.
    if PROTOTYPE_ROUTING != "pd_healthy":
        print(f"  ⚠️  Skipping feature-importance plot (routing = {PROTOTYPE_ROUTING}).")
        return

    if len(proj_kernels) == 0:
        print("  ⚠️  No projection kernels collected — skipping feature-importance plot.")
        return

    try:
        local_kernels  = np.stack([k["text_proj_local"]  for k in proj_kernels], axis=0)
        global_kernels = np.stack([k["text_proj_global"] for k in proj_kernels], axis=0)
        local_kernel   = np.mean(np.abs(local_kernels),  axis=0)
        global_kernel  = np.mean(np.abs(global_kernels), axis=0)
        kernel         = (local_kernel + global_kernel) / 2.0

        half        = kernel.shape[0] // 2
        healthy_w   = kernel[:half, :]
        parkinson_w = kernel[half:, :]

        au_size_h  = half // SEQUENCE_LENGTH
        au_size_pd = (kernel.shape[0] - half) // SEQUENCE_LENGTH

        importance_h = np.array([
            np.mean(np.abs(healthy_w[i * au_size_h:(i + 1) * au_size_h, :]))
            for i in range(SEQUENCE_LENGTH)
        ])
        importance_pd = np.array([
            np.mean(np.abs(parkinson_w[i * au_size_pd:(i + 1) * au_size_pd, :]))
            for i in range(SEQUENCE_LENGTH)
        ])
        importance_h  = importance_h  / importance_h.max()
        importance_pd = importance_pd / importance_pd.max()

        print(f"  ✅ Feature importance averaged across {len(proj_kernels)} trained models.")

    except Exception as e:
        # FIX-2: do NOT generate random placeholder importances.
        print(f"  ⚠️  Could not average text_proj weights ({e}). "
              f"Skipping feature-importance plot.")
        return

    sort_idx     = np.argsort(importance_pd)[::-1]
    feats_sorted = [FEATURES[i] for i in sort_idx]
    pd_sorted    = importance_pd[sort_idx]
    hl_sorted    = importance_h[sort_idx]
    x            = np.arange(SEQUENCE_LENGTH)
    width        = 0.38

    fig, ax = plt.subplots(figsize=(13, 6))
    b1 = ax.bar(x - width / 2, pd_sorted, width,
                color='#AFA9EC', edgecolor='#534AB7', linewidth=0.9,
                label='Parkinson embedding (DDCA)', zorder=3)
    b2 = ax.bar(x + width / 2, hl_sorted, width,
                color='#5DCAA5', edgecolor='#0F6E56', linewidth=0.9,
                label='Healthy embedding (CDCA)', zorder=3)

    for bar in b1[:4]:
        bar.set_color('#7F77DD')
        bar.set_edgecolor('#26215C')
        bar.set_linewidth(2.0)

    ax.set_ylim(0, 1.20)
    ax.set_xticks(x)
    ax.set_xticklabels(feats_sorted, fontsize=11)
    ax.set_ylabel('Normalised importance (mean |weight|)', fontsize=12)
    ax.set_title('Feature importance per action unit — text projection weights\n'
                 'Fusion v3 / No Augmentation',
                 fontsize=13, fontweight='bold', pad=14)
    clean_ax(ax)
    p1 = mpatches.Patch(facecolor='#7F77DD', edgecolor='#26215C', linewidth=1.5,
                        label='Top 4 PD markers')
    p2 = mpatches.Patch(facecolor='#AFA9EC', edgecolor='#534AB7', linewidth=0.9,
                        label='Parkinson embedding (DDCA)')
    p3 = mpatches.Patch(facecolor='#5DCAA5', edgecolor='#0F6E56', linewidth=0.9,
                        label='Healthy embedding (CDCA)')
    ax.legend(handles=[p1, p2, p3], fontsize=10, frameon=False, loc='upper right')
    fig.text(0.5, -0.02,
             f'Weights averaged across {len(proj_kernels)} trained models '
             f'(all folds × seeds × reps)   |   '
             f'Healthy half: dims 0–511 · Parkinson half: dims 512–1023',
             ha='center', fontsize=9, color='#5F5E5A')
    plt.tight_layout()
    plt.savefig(f'fusion_v3_noAug_feature_importance{tag}.png', dpi=150,
                bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  ✅ Saved: fusion_v3_noAug_feature_importance{tag}.png")


def plot_roc_pr(y_true, y_prob, tag=""):
    y_true = np.asarray(y_true); y_prob = np.asarray(y_prob)
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    roc_auc_val = roc_auc_score(y_true, y_prob)
    ap_val      = average_precision_score(y_true, y_prob)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(fpr, tpr, color='#534AB7', linewidth=2.2,
                 label=f'ROC (AUC = {roc_auc_val:.3f})')
    axes[0].plot([0, 1], [0, 1], '--', color='#888', linewidth=1.2)
    axes[0].set_xlabel('False positive rate', fontsize=11)
    axes[0].set_ylabel('True positive rate', fontsize=11)
    axes[0].set_title('ROC curve — aggregated out-of-fold', fontsize=12, fontweight='bold')
    axes[0].legend(frameon=False, loc='lower right', fontsize=10)

    axes[1].plot(rec, prec, color='#D85A30', linewidth=2.2,
                 label=f'PR (AP = {ap_val:.3f})')
    axes[1].set_xlabel('Recall', fontsize=11)
    axes[1].set_ylabel('Precision', fontsize=11)
    axes[1].set_title('Precision–Recall curve (PD class)', fontsize=12, fontweight='bold')
    axes[1].legend(frameon=False, loc='lower left', fontsize=10)

    for ax in axes:
        for s in ['top', 'right']:
            ax.spines[s].set_visible(False)
        ax.spines['left'].set_color('#cccccc')
        ax.spines['bottom'].set_color('#cccccc')
        ax.grid(color='#cccccc', linewidth=0.6, zorder=0)
        ax.set_axisbelow(True)

    plt.tight_layout()
    plt.savefig(f'fusion_v3_noAug_roc_pr{tag}.png', dpi=200,
                bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  ✅ Saved: fusion_v3_noAug_roc_pr{tag}.png")


# ==========================================
# STATISTICAL COMPARISON
# ==========================================
def statistics_comparison(tag_a, tag_b, label_a="A", label_b="B"):
    """
    Paired t-test and Wilcoxon signed-rank test on per-fold accuracies produced
    by two runs (e.g., full model vs. CNN-only). Requires both runs to have
    used the same OUTER_CV_SEEDS so folds are paired.

    Usage:
        from Final_Thesis import statistics_comparison
        statistics_comparison("full_pd_healthy", "cnn_only_pd_healthy",
                              "NeuroVista", "CNN-only")
    """
    from scipy import stats as sps

    a = np.load(f"fold_accs_{tag_a}.npy")
    b = np.load(f"fold_accs_{tag_b}.npy")
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}. "
                         "Both runs must use the same CV structure.")

    diff = a - b
    t_stat, t_p = sps.ttest_rel(a, b)
    try:
        w_stat, w_p = sps.wilcoxon(a, b)
    except ValueError:
        w_stat, w_p = float('nan'), float('nan')

    print(f"\n── Paired comparison: {label_a} vs {label_b} ──")
    print(f"  N pairs              : {len(a)}")
    print(f"  Mean {label_a}        : {a.mean():.4f}")
    print(f"  Mean {label_b}        : {b.mean():.4f}")
    print(f"  Mean difference      : {diff.mean():.4f}")
    print(f"  Paired t-stat, p     : t = {t_stat:.4f}, p = {t_p:.4f}")
    print(f"  Wilcoxon stat, p     : W = {w_stat}, p = {w_p:.4f}")

    alpha = 0.05
    n_comparisons = 3
    bonf = alpha / n_comparisons
    print(f"  Bonferroni threshold : {bonf:.4f}")
    print(f"  Significant (raw)    : {'YES' if t_p < alpha    else 'NO'}")
    print(f"  Significant (Bonf.)  : {'YES' if t_p < bonf     else 'NO'}\n")


# ==========================================
# ENSEMBLE TRAINING
# ==========================================
def train_ensemble():
    print("=" * 60)
    print("EXPERIMENT: WITH FUSION  |  NO AUGMENTATION  |  v3.5")
    print(f"  Prototype routing: {PROTOTYPE_ROUTING} (DDCA, CDCA)")
    print(f"  Two-phase train : frozen text proj → unfrozen at epoch {FREEZE_EPOCHS}")
    print(f"  Outer CV        : {N_CV_REPETITIONS} repetitions × 5 folds, seeds {OUTER_CV_SEEDS}")
    print(f"  Inner val frac  : {INNER_VAL_FRAC} (subject-grouped, per seed)")
    print("=" * 60)

    emb_healthy, emb_parkinson = load_text_embeddings()
    emb_healthy, emb_parkinson = apply_ablation(emb_healthy, emb_parkinson, ABLATION_MODE)
    tag = f"_{ABLATION_MODE}_{PROTOTYPE_ROUTING}"

    X_loc, X_glob, y, sample_ids, subject_ids = load_hybrid_data()
    validate_no_data_leakage(sample_ids, y, subject_ids)

    all_true, all_preds, all_probs = [], [], []
    all_subject_ids_oof = []           # FIX-1: track subject ids per OOF prediction
    all_sample_ids_oof  = []           # FIX-1: track video ids per OOF prediction
    all_rep_ids_oof     = []
    all_fold_ids_oof    = []
    results             = []
    all_histories       = []
    proj_kernels        = []
    per_rep_accs        = []

    for rep, cv_seed in enumerate(OUTER_CV_SEEDS[:N_CV_REPETITIONS], 1):
        print(f"\n{'#'*25} OUTER CV REP {rep}/{N_CV_REPETITIONS} (seed {cv_seed}) {'#'*25}")
        kfold = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=cv_seed)
        rep_results = []

        for fold, (train_idx, val_idx) in enumerate(
                kfold.split(X_loc, y, groups=subject_ids), 1):
            print(f"\n{'='*20} REP {rep} · FOLD {fold} / 5 {'='*20}")
            Xl_vl, Xg_vl, y_vl = X_loc[val_idx], X_glob[val_idx], y[val_idx]
            subj_vl            = subject_ids[val_idx]           # FIX-1
            samp_vl            = sample_ids[val_idx]            # FIX-1

            fold_probs = []
            for i, seed in enumerate(SEEDS, 1):
                print(f"\n--- Rep {rep} · Fold {fold} · Variant {i}/3 (seed {seed}) ---")
                tf.random.set_seed(seed); np.random.seed(seed)

                Xl_tr, Xg_tr, y_tr, Xl_iv, Xg_iv, y_iv = make_inner_split(
                    X_loc, X_glob, y, subject_ids, train_idx,
                    val_frac=INNER_VAL_FRAC, seed=seed
                )
                print(f"    inner-train: {len(y_tr)} samples  |  "
                      f"inner-val: {len(y_iv)} samples  |  "
                      f"subjects(inner-val): {len(np.unique(subject_ids[train_idx]))} total in fold")

                model = build_hybrid_model(emb_healthy, emb_parkinson, PROTOTYPE_ROUTING)

                total  = sum(tf.size(w).numpy() for w in model.trainable_weights)
                frozen = sum(tf.size(w).numpy() for w in model.non_trainable_weights)
                print(f"    Phase 1: {total:,} trainable / {frozen:,} frozen (text projection)")

                print(f"\n    [Phase 1] Training for {FREEZE_EPOCHS} epochs...")
                cb_phase1 = [
                    EarlyStopping(monitor="val_loss", patience=35,
                                  restore_best_weights=True),
                    ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                      patience=7, min_lr=1e-6),
                ]
                hist1 = model.fit(
                    [Xl_tr, Xg_tr], y_tr,
                    validation_data=([Xl_iv, Xg_iv], y_iv),
                    epochs=FREEZE_EPOCHS, batch_size=BATCH_SIZE,
                    callbacks=cb_phase1, verbose=1
                )

                print(f"\n    [Phase 2] Unfreezing text projection layers and recompiling...")
                model.get_layer("text_proj_local").trainable  = True
                model.get_layer("text_proj_global").trainable = True
                model.compile(optimizer=tf.keras.optimizers.Adam(5e-5),
                              loss='binary_crossentropy', metrics=['accuracy'])

                cb_phase2 = [
                    EarlyStopping(monitor="val_loss", patience=35,
                                  restore_best_weights=True),
                    ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                      patience=7, min_lr=1e-6),
                    ModelCheckpoint(
                        f"rep{rep}_fold{fold}_m{i}_v3_fusion{tag}.weights.h5",
                        monitor="val_loss", save_best_only=True,
                        save_weights_only=True
                    ),
                ]
                hist2 = model.fit(
                    [Xl_tr, Xg_tr], y_tr,
                    validation_data=([Xl_iv, Xg_iv], y_iv),
                    epochs=EPOCHS - FREEZE_EPOCHS, batch_size=BATCH_SIZE,
                    callbacks=cb_phase2, verbose=1
                )

                combined_history = {}
                for k in hist1.history.keys():
                    combined_history[k] = hist1.history[k] + hist2.history.get(k, [])
                all_histories.append(combined_history)

                try:
                    proj_kernels.append({
                        "text_proj_local":  model.get_layer("text_proj_local").get_weights()[0].copy(),
                        "text_proj_global": model.get_layer("text_proj_global").get_weights()[0].copy(),
                    })
                except Exception as e:
                    print(f"    ⚠️  Could not capture projection kernels: {e}")

                fold_probs.append(model.predict([Xl_vl, Xg_vl], verbose=0).flatten())

            ensemble_prob = np.mean(fold_probs, axis=0)
            ensemble_pred = (ensemble_prob > 0.5).astype(int)
            acc = accuracy_score(y_vl, ensemble_pred)
            print(f"\n✅ Rep {rep} · Fold {fold} Ensemble Accuracy: {acc:.4f}")
            results.append(acc); rep_results.append(acc)
            all_true.extend(y_vl.tolist())
            all_preds.extend(ensemble_pred.tolist())
            all_probs.extend(ensemble_prob.tolist())
            all_subject_ids_oof.extend(subj_vl.tolist())        # FIX-1
            all_sample_ids_oof.extend(samp_vl.tolist())         # FIX-1
            all_rep_ids_oof.extend([rep] * len(val_idx))
            all_fold_ids_oof.extend([fold] * len(val_idx))

        per_rep_accs.append(np.mean(rep_results))

    mean_acc = np.mean(results)
    std_acc  = np.std(results)
    rep_std  = np.std(per_rep_accs)

    print(f"\nFINAL — WITH FUSION / NO AUGMENTATION / v3.5")
    for r_i, r_val in enumerate(results, 1):
        print(f"  Fold {r_i}: {r_val:.4f}")
    print(f"  Mean CV Accuracy: {mean_acc:.4f} ± {std_acc:.4f}  (across reps×folds)")
    print(f"  Rep-level means : {[round(v, 4) for v in per_rep_accs]}  (SD {rep_std:.4f})")

    # ── Aggregate repeated outer-CV predictions before metrics ────
    all_samp_arr = np.asarray(all_sample_ids_oof)
    all_subj_arr = np.asarray(all_subject_ids_oof)
    aggregated = aggregate_oof_predictions(
        all_samp_arr, all_subj_arr, all_true, all_probs
    )
    (agg_samp_arr, agg_subj_arr, all_true_arr,
     all_probs_arr, all_preds_arr) = aggregated

    roc_auc_pt = roc_auc_score(all_true_arr, all_probs_arr)
    pr_auc_pt  = average_precision_score(all_true_arr, all_probs_arr)
    brier_pt   = brier_score_loss(all_true_arr, all_probs_arr)
    ece_pt     = expected_calibration_error(all_true_arr, all_probs_arr, n_bins=10)
    acc_pt     = acc_metric(all_true_arr, all_probs_arr)
    sens, spec, (tp, tn, fp, fn) = sensitivity_specificity(all_true_arr, all_preds_arr)

    acc_pt,    acc_lo,    acc_hi    = bootstrap_ci_subjects(
        all_true_arr, all_probs_arr, agg_subj_arr, acc_metric,
        n_boot=2000, seed=0)
    roc_auc_pt, roc_lo, roc_hi = bootstrap_ci_subjects(
        all_true_arr, all_probs_arr, agg_subj_arr, roc_auc_score,
        n_boot=2000, seed=0)
    pr_auc_pt, pr_lo, pr_hi   = bootstrap_ci_subjects(
        all_true_arr, all_probs_arr, agg_subj_arr, average_precision_score,
        n_boot=2000, seed=0)
    brier_pt, br_lo, br_hi    = bootstrap_ci_subjects(
        all_true_arr, all_probs_arr, agg_subj_arr, brier_score_loss,
        n_boot=2000, seed=0)
    ece_pt, ece_lo, ece_hi    = bootstrap_ci_subjects(
        all_true_arr, all_probs_arr, agg_subj_arr,
        lambda yt, yp: expected_calibration_error(yt, yp, n_bins=10),
        n_boot=2000, seed=0)

    print("\n── Screening-relevant metrics (subject-level bootstrap CI) ──")
    print(f"  Accuracy         : {acc_pt:.4f}  (95% CI {acc_lo:.4f}–{acc_hi:.4f})")
    print(f"  ROC-AUC          : {roc_auc_pt:.4f}  (95% CI {roc_lo:.4f}–{roc_hi:.4f})")
    print(f"  PR-AUC (PD)      : {pr_auc_pt:.4f}  (95% CI {pr_lo:.4f}–{pr_hi:.4f})")
    print(f"  Sensitivity (PD) : {sens:.4f}")
    print(f"  Specificity      : {spec:.4f}")
    print(f"  Brier score      : {brier_pt:.4f}  (95% CI {br_lo:.4f}–{br_hi:.4f})")
    print(f"  ECE (10 bins)    : {ece_pt:.4f}  (95% CI {ece_lo:.4f}–{ece_hi:.4f})")
    print(f"  Confusion matrix : TP={tp}  TN={tn}  FP={fp}  FN={fn}")

    report_dict = classification_report(
        all_true_arr, all_preds_arr,
        target_names=['Healthy', 'Parkinson'],
        output_dict=True,
        zero_division=0,
    )
    report = classification_report(
        all_true_arr, all_preds_arr,
        target_names=['Healthy', 'Parkinson'],
        zero_division=0,
    )
    parkinson_metrics = report_dict['Parkinson']

    # ── Persist all results (FIX-1: sample_ids and subject_ids now stored separately) ──
    save_fold_results(
        results, all_true, all_preds, all_probs,
        sample_ids=all_samp_arr,
        subject_ids=all_subj_arr,
        tag=tag,
        rep_ids=all_rep_ids_oof,
        fold_ids=all_fold_ids_oof,
        aggregated=aggregated,
    )

    with open(f"fusion_v3_noAug_report{tag}.txt", "w", encoding="utf-8") as f:
        f.write(f"WITH FUSION v3.5 / NO AUGMENTATION\n"
                f"Ablation mode: {ABLATION_MODE}\n"
                f"Prototype routing: {PROTOTYPE_ROUTING} (DDCA, CDCA)\n"
                f"Outer CV: {N_CV_REPETITIONS} repetitions × 5 folds, seeds {OUTER_CV_SEEDS}\n"
                f"Inner val fraction: {INNER_VAL_FRAC} (subject-grouped)\n"
                f"Mean CV Accuracy (reps×folds): {mean_acc:.4f}\n"
                f"SD across reps×folds: {std_acc:.4f}\n"
                f"Per-rep mean accuracies: {[round(v, 4) for v in per_rep_accs]}\n"
                f"SD across reps: {rep_std:.4f}\n"
                f"Per-fold accuracies: {[round(r, 4) for r in results]}\n"
                f"Parkinson precision: {parkinson_metrics['precision']:.4f}\n"
                f"Parkinson recall: {parkinson_metrics['recall']:.4f}\n"
                f"\n── SCREENING-RELEVANT METRICS (subject-level bootstrap CI) ──\n"
                f"Accuracy         : {acc_pt:.4f}  (95% CI {acc_lo:.4f}–{acc_hi:.4f})\n"
                f"ROC-AUC          : {roc_auc_pt:.4f}  (95% CI {roc_lo:.4f}–{roc_hi:.4f})\n"
                f"PR-AUC (PD class): {pr_auc_pt:.4f}  (95% CI {pr_lo:.4f}–{pr_hi:.4f})\n"
                f"Sensitivity (PD) : {sens:.4f}\n"
                f"Specificity      : {spec:.4f}\n"
                f"Brier score      : {brier_pt:.4f}  (95% CI {br_lo:.4f}–{br_hi:.4f})\n"
                f"ECE (10 bins)    : {ece_pt:.4f}  (95% CI {ece_lo:.4f}–{ece_hi:.4f})\n"
                f"Confusion matrix : TP={tp}  TN={tn}  FP={fp}  FN={fn}\n\n"
                f"{report}")
    print(report)

    cm = confusion_matrix(all_true_arr, all_preds_arr)
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='RdPu',
                xticklabels=['Healthy', 'Parkinson'],
                yticklabels=['Healthy', 'Parkinson'])
    plt.title(f'Fusion v3.5 / No Augmentation ({ABLATION_MODE}): {mean_acc:.4f}')
    plt.savefig(f"fusion_v3_noAug_cm{tag}.png", dpi=300)
    plt.close()

    print("\nGenerating result charts...")
    plot_results(results, all_histories, proj_kernels, mean_acc, std_acc, tag=tag)
    plot_roc_pr(all_true_arr, all_probs_arr, tag=tag)
    print("All charts saved.")


if __name__ == "__main__":
    train_ensemble()