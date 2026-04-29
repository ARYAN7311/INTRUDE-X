import json
import time
from pathlib import Path

from flask import Flask, Response, render_template
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_TEMPLATE_DIR = BASE_DIR / "templates"
app = Flask(__name__, template_folder="templates")
TEMPLATE_DIR = str(DEFAULT_TEMPLATE_DIR if DEFAULT_TEMPLATE_DIR.exists() else FALLBACK_TEMPLATE_DIR)

app = Flask(__name__, template_folder=TEMPLATE_DIR)

torch.manual_seed(42)
np.random.seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
feature_mean = None
feature_std = None


class BalancedIDS(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(10, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 2),
        )

    def forward(self, x):
        return self.net(x)


class DQN(nn.Module):
    def __init__(self, input_dim, action_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, action_dim),
        )

    def forward(self, x):
        return self.net(x)


model = BalancedIDS().to(device)
model.eval()


def generate_dataset(samples=4000):
    X = np.random.uniform(0, 1, (samples, 10)).astype(np.float32)

    score = (
        0.25 * X[:, 0]
        + 0.15 * (X[:, 1] ** 2)
        + 0.20 * np.sin(3 * X[:, 2])
        + 0.15 * (X[:, 3] * X[:, 4])
        + 0.10 * np.exp(-X[:, 5])
        + 0.15 * np.tanh(2 * X[:, 6])
        + 0.08 * X[:, 7]
        + 0.04 * X[:, 8]
    )

    score += np.random.normal(0, 0.03, size=samples)
    threshold = float(np.median(score))
    y = (score > threshold).astype(np.int64)

    return X, y


def standardize_features(X, fit=False):
    global feature_mean, feature_std

    X = np.asarray(X, dtype=np.float32)
    if X.ndim == 1:
        X = X.reshape(1, -1)

    if fit or feature_mean is None or feature_std is None:
        feature_mean = X.mean(axis=0, keepdims=True)
        feature_std = X.std(axis=0, keepdims=True)
        feature_std = np.where(feature_std < 1e-6, 1.0, feature_std)

    return (X - feature_mean) / feature_std


def inverse_standardize(X_tensor):
    mean = torch.tensor(feature_mean, dtype=torch.float32, device=X_tensor.device)
    std = torch.tensor(feature_std, dtype=torch.float32, device=X_tensor.device)
    return X_tensor * std + mean


def malicious_probability(X_tensor):
    model.eval()
    with torch.no_grad():
        probs = torch.softmax(model(X_tensor), dim=1)
    return probs[:, 1]


def sample_attack_instance(pool_size=512):
    ensure_model_ready()

    X_raw, y = generate_dataset(pool_size)
    malicious_mask = y == 1

    if np.any(malicious_mask):
        X_raw = X_raw[malicious_mask]

    X_scaled = standardize_features(X_raw)
    X_tensor = torch.tensor(X_scaled, dtype=torch.float32, device=device)
    probs = malicious_probability(X_tensor)
    idx = int(torch.argmax(probs).item())

    base = X_tensor[idx : idx + 1].clone().detach()
    label = torch.tensor([1], dtype=torch.long, device=device)
    return base, label


def compute_metrics(X_clean, y_true, X_adv):
    with torch.no_grad():
        clean_probs = torch.softmax(model(X_clean), dim=1)
        adv_probs = torch.softmax(model(X_adv), dim=1)

    clean_preds = torch.argmax(clean_probs, dim=1)
    adv_preds = torch.argmax(adv_probs, dim=1)

    raw_clean = inverse_standardize(X_clean)
    raw_adv = inverse_standardize(X_adv)

    score = float(adv_probs[0, 1].item())
    perturbation = float(torch.mean(torch.abs(raw_adv - raw_clean)).item())
    margin = float(abs(score - 0.5))
    success_flag = int(
        clean_preds[0].item() == y_true[0].item() and adv_preds[0].item() != y_true[0].item()
    )

    return {
        "score": score,
        "perturbation": perturbation,
        "margin": margin,
        "success": success_flag,
        "clean_score": float(clean_probs[0, 1].item()),
        "raw_adv": raw_adv,
    }


def train_model():
    global model

    X, y = generate_dataset(5000)
    indices = np.random.permutation(len(X))
    split = int(len(X) * 0.7)

    train_idx = indices[:split]
    test_idx = indices[split:]

    X_train = standardize_features(X[train_idx], fit=True)
    X_test = standardize_features(X[test_idx])

    X_train = torch.tensor(X_train, dtype=torch.float32, device=device)
    X_test = torch.tensor(X_test, dtype=torch.float32, device=device)
    y_train = torch.tensor(y[train_idx], dtype=torch.long, device=device)
    y_test = torch.tensor(y[test_idx], dtype=torch.long, device=device)

    model = BalancedIDS().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(15):
        model.train()

        outputs = model(X_train)
        loss = criterion(outputs, y_train)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if epoch % 2 == 0:
            print(f"Epoch {epoch}, Loss: {loss.item():.4f}")

    model.eval()

    with torch.no_grad():
        test_preds = torch.argmax(model(X_test), dim=1)
        test_acc = (test_preds == y_test).float().mean().item()

    print(f"Validation accuracy: {test_acc:.4f}")


def ensure_model_ready():
    if feature_mean is None or feature_std is None:
        print("Training IDS model...")
        train_model()
        print("Training complete.")


def fgsm_attack(model_ref, X, y, epsilon=0.15):
    model_ref.eval()

    X_adv = X.clone().detach().requires_grad_(True)
    outputs = model_ref(X_adv)
    loss = nn.CrossEntropyLoss()(outputs, y)

    model_ref.zero_grad()
    loss.backward()

    X_adv = X_adv + epsilon * X_adv.grad.sign()
    return X_adv.detach()


def pgd_attack(model_ref, X, y, epsilon=0.25, alpha=0.02, iterations=15):
    model_ref.eval()

    X_adv = X.clone().detach()

    for _ in range(iterations):
        X_adv.requires_grad = True

        outputs = model_ref(X_adv)
        loss = nn.CrossEntropyLoss()(outputs, y)

        model_ref.zero_grad()
        loss.backward()

        X_adv = X_adv + alpha * X_adv.grad.sign()
        eta = torch.clamp(X_adv - X, min=-epsilon, max=epsilon)
        X_adv = (X + eta).detach()

    return X_adv


def blackbox_dqn_attack(model_ref, X, y, episodes=10, epsilon=0.35, k=5):
    model_ref.eval()

    n_features = X.shape[1]
    dqn = DQN(n_features, n_features).to(device)
    optimizer = optim.Adam(dqn.parameters(), lr=0.001)

    X_adv = X.clone().detach()
    gamma = 0.9

    for _ in range(episodes):
        for i in range(len(X_adv)):
            state = X_adv[i].unsqueeze(0)

            if np.random.rand() < 0.2:
                actions = np.random.choice(n_features, k, replace=False)
            else:
                q_values = dqn(state)
                actions = torch.topk(q_values, k).indices.squeeze(0).detach().cpu().numpy()

            new_state = state.clone()
            for action in actions:
                new_state[0, action] += epsilon * np.random.choice([-1, 1])

            with torch.no_grad():
                probs_before = torch.softmax(model_ref(state), dim=1)
                probs_after = torch.softmax(model_ref(new_state), dim=1)

            true_class = y[i].item()
            confidence_drop = (probs_before[0, true_class] - probs_after[0, true_class]).item()
            pred_after = torch.argmax(probs_after, dim=1).item()

            reward = confidence_drop
            if pred_after != true_class:
                reward += 2.0

            q_values = dqn(state)
            target = q_values.clone().detach()

            for action in actions:
                target[0, action] = reward + gamma * torch.max(q_values).item()

            loss = nn.MSELoss()(q_values, target)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if reward > 0:
                X_adv[i] = new_state.squeeze(0)

    return X_adv


def blackbox_phishing_attack(model_ref, X, y, episodes=6):
    model_ref.eval()

    X_adv = X.clone().detach()

    for _ in range(episodes):
        for i in range(len(X_adv)):
            state = X_adv[i].clone().detach()

            urgency = np.random.uniform(0.6, 1.0)
            trust = np.random.uniform(0.5, 1.0)
            familiarity = np.random.uniform(0.4, 1.0)
            randomness = np.random.uniform(-0.2, 0.2)

            human_weight = (
                0.4 * urgency
                + 0.3 * trust
                + 0.2 * familiarity
                + 0.1 * randomness
            )

            noise = torch.randn_like(state)
            perturb = human_weight * 0.3 * noise
            new_state = state + perturb

            with torch.no_grad():
                probs_before = torch.softmax(model_ref(state.unsqueeze(0)), dim=1)
                probs_after = torch.softmax(model_ref(new_state.unsqueeze(0)), dim=1)

            true_class = y[i].item()
            reward = (probs_before[0, true_class] - probs_after[0, true_class]).item()
            pred_after = torch.argmax(probs_after, dim=1).item()

            if pred_after != true_class:
                reward += 1.5

            if reward > 0:
                X_adv[i] = new_state
            else:
                X_adv[i] = state + torch.randn_like(state) * 0.1

    return X_adv


def hybrid_attack(model_ref, X, y):
    X_adv = pgd_attack(model_ref, X, y, epsilon=0.25, alpha=0.02, iterations=10)
    X_adv = blackbox_phishing_attack(model_ref, X_adv, y, episodes=3)
    return X_adv


def click_probability(raw_tensor):
    raw = torch.clamp(raw_tensor, 0.0, 1.0)
    click_prob = (
        0.3 * raw[:, 0]
        + 0.25 * raw[:, 1]
        + 0.2 * raw[:, 3]
        + 0.25 * raw[:, 7]
    )
    return torch.clamp(click_prob, 0.0, 1.0)


def stream_attack(attack_fn, include_click_prob=False):
    ensure_model_ready()

    trials = 50
    successes = 0

    all_scores = []
    all_perturb = []

    for t in range(1, trials + 1):
        X_base, y_true = sample_attack_instance()
        X_adv = attack_fn(model, X_base, y_true)

        metrics = compute_metrics(X_base, y_true, X_adv)
        if metrics["success"]:
            successes += 1

        score = float(np.clip(metrics["score"], 0.0, 1.0))
        perturbation = float(max(metrics["perturbation"], 0.0))
        margin = float(metrics["margin"])
        asr = successes / t

        payload = {
            "trial": t,
            "score": score,
            "asr": asr,
            "perturbation": perturbation,
            "margin": margin,
            "success": metrics["success"],
        }

        if include_click_prob:
            payload["click_prob"] = float(click_probability(metrics["raw_adv"]).item())

        all_scores.append(score)
        all_perturb.append(perturbation)

        yield f"data:{json.dumps(payload)}\n\n"

        if t == trials:
            summary = {
                "final_asr": float(asr),
                "avg_score": float(np.mean(all_scores)),
                "min_score": float(np.min(all_scores)),
                "max_score": float(np.max(all_scores)),
                "avg_perturb": float(np.mean(all_perturb)),
            }
            yield f"data:{json.dumps({'summary': summary})}\n\n"

        time.sleep(0.3)


def simulate_attack():
    return stream_attack(
        lambda model_ref, X, y: blackbox_dqn_attack(
            model_ref, X, y, episodes=10, epsilon=0.35, k=5
        )
    )


def simulate_phishing():
    return stream_attack(
        lambda model_ref, X, y: blackbox_phishing_attack(model_ref, X, y, episodes=6),
        include_click_prob=True,
    )


def simulate_fgsm():
    return stream_attack(
        lambda model_ref, X, y: fgsm_attack(model_ref, X, y, epsilon=0.15)
    )


def simulate_pgd():
    return stream_attack(
        lambda model_ref, X, y: pgd_attack(
            model_ref, X, y, epsilon=0.25, alpha=0.02, iterations=15
        )
    )


def simulate_hybrid():
    return stream_attack(hybrid_attack)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/run")
def run():
    return Response(simulate_attack(), mimetype="text/event-stream")


@app.route("/phishing")
def phishing():
    return Response(simulate_phishing(), mimetype="text/event-stream")


@app.route("/hybrid")
def hybrid():
    return Response(simulate_hybrid(), mimetype="text/event-stream")


@app.route("/fgsm")
def fgsm():
    return Response(simulate_fgsm(), mimetype="text/event-stream")


@app.route("/pgd")
def pgd():
    return Response(simulate_pgd(), mimetype="text/event-stream")


if __name__ == "__main__":
    ensure_model_ready()
    app.run(debug=True)
