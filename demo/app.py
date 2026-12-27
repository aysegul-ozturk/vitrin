"""Vitrin demo: a thin Streamlit client over the API.

    VITRIN_API_URL=http://localhost:8000 streamlit run demo/app.py

Three views: two search systems side by side, recommendations with the
reasons the ranker gives, and a live event that changes a user's
recommendations through the event pipeline (API -> outbox -> worker ->
profile). The demo has no model code of its own; everything it shows comes
from the same endpoints the load test exercises.
"""
import os
import time
import uuid
from datetime import datetime, timedelta

import httpx
import streamlit as st

API = os.environ.get("VITRIN_API_URL", "http://localhost:8000")
EXAMPLE_QUERIES = ["zelda switch", "wireless controller for ps5", "cozy farming game",
                   "retro snes rpg", "mario kart", "headset with mic xbox"]
SYSTEM_LABELS = {
    "bm25": "BM25 (keywords)",
    "bm25_pop": "BM25 + popularity",
    "dense_title": "Dense, title only",
    "dense_full": "Dense, title + description",
    "clip_image": "CLIP, image only",
    "fusion_title_image": "Fusion: title + image",
    "fusion_full_image": "Fusion: full text + image",
    "hybrid": "Hybrid (BM25 + dense, RRF)",
}

st.set_page_config(page_title="Vitrin demo", layout="wide")


@st.cache_resource
def _client(base_url):
    return httpx.Client(base_url=base_url, timeout=30)


def client():
    return _client(API)


def get(path, **params):
    response = client().get(path, params=params)
    response.raise_for_status()
    return response.json()


@st.cache_data(ttl=300)
def _health(base_url):
    return get("/health")


@st.cache_data(ttl=300)
def _example_users(base_url):
    return get("/users/examples", n=12)["users"]


def health():
    return _health(API)


def example_users():
    return _example_users(API)


def label(system):
    return SYSTEM_LABELS.get(system, system)


def money(price):
    return f"${price:.2f}" if price else ""


def product_card(item, badge=None, show_score=True):
    image, text = st.columns([1, 9], vertical_alignment="top")
    if item.get("image_url"):
        image.image(item["image_url"], width=64)
    title = item.get("title") or item["parent_asin"]
    line = f"**{title}**"
    if badge:
        line += f"  `{badge}`"
    text.markdown(line)
    details = [item["parent_asin"], money(item.get("price"))]
    if show_score:
        details.append(f"score {item['score']:.3f}")
    text.caption(" · ".join(d for d in details if d))


def reasons_text(reasons, n=3):
    top = sorted(reasons, key=lambda r: -r["contribution"])[:n]
    return ", ".join(f"{r['feature'].replace('_', ' ')} (+{r['contribution']:.2f})" for r in top)


def timing_caption(body):
    stages = " · ".join(f"{k} {v:.0f} ms" for k, v in body.get("timings_ms", {}).items())
    st.caption(f"{body['took_ms']:.0f} ms in the API" + (f" ({stages})" if stages else ""))


# --- header -----------------------------------------------------------------

try:
    info = health()
except httpx.HTTPError as exc:
    st.error(f"The API at {API} is not reachable ({exc}). Start it with `make api`.")
    st.stop()

st.title("Vitrin")
st.caption(f"Product search and recommendations over {info['catalog_size']:,} Amazon video game "
           f"products. Recommendation snapshot: {info['snapshot_cutoff'][:10]}. "
           "Source and evaluation: github.com/aysegul-ozturk/vitrin")

search_tab, recommend_tab, live_tab = st.tabs(["Search: compare systems", "Recommendations", "Live event"])

# --- search -----------------------------------------------------------------

with search_tab:
    systems = info["search_systems"]
    cols = st.columns([3, 2, 2, 1])
    query = cols[0].text_input("Query", value=st.session_state.get("query", "zelda switch"))
    default_left = systems.index("bm25") if "bm25" in systems else 0
    default_right = systems.index(info["default_search"]) if info["default_search"] in systems else 0
    left = cols[1].selectbox("Left", systems, index=default_left, format_func=label)
    right = cols[2].selectbox("Right", systems, index=default_right, format_func=label)
    k = cols[3].number_input("k", 5, 30, 10)
    st.caption("Try: " + " · ".join(EXAMPLE_QUERIES))

    if query.strip():
        bodies = [get("/search", q=query, k=k, system=s) for s in (left, right)]
        ids = [{r["parent_asin"] for r in b["results"]} for b in bodies]
        both = ids[0] & ids[1]
        st.markdown(f"{len(both)} of {k} results appear in both lists.")
        for col, body, other in zip(st.columns(2), bodies, ids[::-1]):
            with col:
                st.subheader(label(body["system"]))
                timing_caption(body)
                for item in body["results"]:
                    product_card(item, badge=None if item["parent_asin"] in other else "only here")
    with st.expander("What the systems are and how they score"):
        st.markdown(
            "Measured on 47 labelled queries (NDCG@10): BM25 0.71, dense title + description 0.86, "
            "fusion with the image 0.89. The image helps only when the text is thin, and the gain over "
            "dense text is not significant (p = 0.29), so the API serves dense text by default: it is "
            "six times faster under load. Details in docs/evaluation.md and docs/observability.md.")

# --- recommendations --------------------------------------------------------

with recommend_tab:
    users = example_users()
    choices = [u["user_id"] for u in users]
    cols = st.columns([3, 3, 1])
    picked = cols[0].selectbox("Example user", choices,
                               format_func=lambda u: f"{u} ({next(x['history_size'] for x in users if x['user_id'] == u)} past purchases)")
    typed = cols[1].text_input("…or any user id", value="", help="Unknown ids get cold-start recommendations")
    k_rec = cols[2].number_input("k ", 5, 30, 10)
    user = typed.strip() or picked

    body = get("/recommend", user_id=user, k=k_rec)
    history_col, recs_col = st.columns([2, 3])
    with history_col:
        st.subheader("History")
        past = get(f"/users/{user}/history", k=10)["results"]
        if not past:
            st.info("No history: this user gets the cold-start ranking (recent popularity).")
        for item in past:
            product_card(item, badge="live event" if item["source"] == "event" else None, show_score=False)
    with recs_col:
        st.subheader("Recommended")
        timing_caption(body)
        if not body["known_user"]:
            st.caption("Unknown user: recent popularity, no personal reasons.")
        for item in body["results"]:
            product_card(item)
            if item.get("reasons"):
                st.caption("why: " + reasons_text(item["reasons"]))
    with st.expander("How recommendations are made"):
        st.markdown(
            "Candidates come from co-occurrence, content similarity to the last five items and recent "
            "popularity; a LambdaMART ranker (LightGBM) orders them with 21 features. The reasons are the "
            "features with the largest positive contributions (SHAP values from LightGBM) to that item's "
            "score. On the test split the ranker beats recent popularity by 20% NDCG@10 (p = 0.0001). "
            "Details in docs/recommendation.md.")

# --- live event -------------------------------------------------------------

with live_tab:
    st.markdown("Pick a user, buy something, and watch the recommendations change. The event goes "
                "through the same path as production traffic: the API stores it with a job in one "
                "transaction, the worker rebuilds the user's profile, and the next request reads it.")
    if "demo_user" not in st.session_state:
        st.session_state.demo_user = f"demo-{uuid.uuid4().hex[:6]}"
    cols = st.columns([2, 3])
    live_user = cols[0].text_input("User id", value=st.session_state.demo_user,
                                   help="A fresh id starts as a cold user")
    find = cols[1].text_input("Find a product to buy", value="pokemon")

    if find.strip():
        options = get("/search", q=find, k=8)["results"]
        product = st.radio("Product", options, format_func=lambda p: f"{p['title']} ({money(p.get('price'))})",
                           horizontal=False)
        if st.button("Buy", type="primary"):
            before = get("/recommend", user_id=live_user, k=10, explain=False)
            # Stamp demo events just after the snapshot, so the ranker's
            # recency features treat them as the newest activity.
            n = st.session_state.get("demo_events", 0) + 1
            st.session_state.demo_events = n
            occurred = datetime.fromisoformat(info["snapshot_cutoff"]) + timedelta(minutes=n)
            event = {"event_id": str(uuid.uuid4()), "user_id": live_user, "parent_asin": product["parent_asin"],
                     "event_type": "purchase", "occurred_at": occurred.isoformat()}
            started = time.perf_counter()
            client().post("/events", json=event).raise_for_status()
            with st.spinner("Waiting for the worker to update the profile…"):
                after = None
                for _ in range(40):
                    after = get("/recommend", user_id=live_user, k=10)
                    if after["pending_events"] == 0:
                        break
                    time.sleep(0.25)
            elapsed = time.perf_counter() - started
            if after["pending_events"]:
                st.warning("The worker has not processed the event yet; is it running (`make api` starts it)?")
            else:
                st.success(f"Event stored and processed in {elapsed:.1f} s; the profile now has "
                           f"{after['profile_events']} event(s).")
            st.session_state.live_result = (before, after)

    if "live_result" in st.session_state:
        before, after = st.session_state.live_result
        old = {r["parent_asin"] for r in before["results"]}
        b_col, a_col = st.columns(2)
        with b_col:
            st.subheader("Before")
            for item in before["results"]:
                product_card(item)
        with a_col:
            st.subheader("After")
            for item in after["results"]:
                product_card(item, badge=None if item["parent_asin"] in old else "new")
                if item.get("reasons"):
                    st.caption("why: " + reasons_text(item["reasons"]))
