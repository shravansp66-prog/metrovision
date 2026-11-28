import math
import os
import sqlite3
import tempfile
import gc
import hmac
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from DETECTION.crowd_detector import CrowdDetector
from UTILS.train_storage import (
    COACH_NUMBERS,
    DEFAULT_STATION,
)
from UTILS.video_utils import open_video


PROJECT_DIR = Path(__file__).resolve().parent
TRAINS = {
    "TRAIN_1": "Train 1 – Towards Madavara",
    "TRAIN_2": "Train 2 – Towards Silk Institute",
}
ANALYSIS_MODES = {
    "Judge demo (fastest)": {
        "model": "yolov8n.pt",
        "image_size": 640,
        "frame_stride": 20,
        "max_samples_per_coach": 18,
    },
    "Balanced (recommended)": {
        "model": "yolov8m.pt",
        "image_size": 960,
        "frame_stride": 8,
        "max_samples_per_coach": 60,
    },
    "Fast preview (lower detection recall)": {
        "model": "yolov8n.pt",
        "image_size": 640,
        "frame_stride": 15,
        "max_samples_per_coach": 36,
    },
    "Full detail": {
        "model": "yolov8m.pt",
        "image_size": 1280,
        "frame_stride": 1,
        "max_samples_per_coach": 250,
    },
}

st.set_page_config(
    page_title="Smart Metro Crowd Management",
    page_icon="🚇",
    layout="wide",
)

try:
    cloud_database_url = st.secrets.get("DATABASE_URL")
    admin_password = st.secrets.get("ADMIN_PASSWORD")
except Exception:
    cloud_database_url = None
    admin_password = None

if cloud_database_url:
    os.environ["DATABASE_URL"] = cloud_database_url
    import psycopg

    DATABASE_ERRORS = (OSError, ValueError, sqlite3.Error, psycopg.Error)
    from UTILS.postgres_storage import (
        get_analysis_history,
        get_latest_train_results,
        get_train_settings,
        get_train_stations,
        save_train_results,
        save_train_settings,
    )
    ANALYSIS_MODES = {
        name: mode for name, mode in ANALYSIS_MODES.items()
        if mode["model"] == "yolov8n.pt"
    }
else:
    DATABASE_ERRORS = (OSError, ValueError, sqlite3.Error)
    from UTILS.train_storage import (
        get_analysis_history,
        get_latest_train_results,
        get_train_settings,
        get_train_stations,
        save_train_results,
        save_train_settings,
    )

st.markdown(
    """
    <style>
    .stApp { background: #f3f6fa; }
    [data-testid="stSidebar"] { background: #092a4d; }
    [data-testid="stSidebar"] * { color: #fff; }
    h1, h2, h3 { color: #092a4d; }
    [data-testid="stMetric"] {
        background: #fff; border: 1px solid #dce5ef; border-radius: 12px;
        padding: 14px; box-shadow: 0 3px 12px rgba(9,42,77,.06);
    }
    .coach-card {
        background: #fff; border: 1px solid #dce5ef; border-radius: 12px;
        padding: 18px; margin-bottom: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.title("🚇 Metro Crowd System")
    panel = st.radio("Select panel", ["Passenger Panel", "Admin Panel"])
    st.divider()
    st.caption("AI crowd monitoring · prerecorded video analysis")
if cloud_database_url and st.session_state.get("admin_authenticated"):
    with st.sidebar:
        if st.button("Log out of Admin"):
            st.session_state["admin_authenticated"] = False
            st.rerun()


@st.cache_resource(max_entries=1)
def load_detector(model_name, confidence, image_size):
    return CrowdDetector(
        str(PROJECT_DIR / model_name),
        confidence=confidence,
        image_size=image_size,
    )


def release_cached_detector():
    load_detector.clear()
    gc.collect()


release_cached_detector()


def classify_crowd(average_passenger_count, low_threshold, medium_threshold):
    return CrowdDetector.classify_passenger_count(
        average_passenger_count, low_threshold, medium_threshold
    )


def render_level(level):
    styles = {
        "LOW": ("#137333", "#e6f4ea"),
        "MEDIUM": ("#9a5a00", "#fff4e5"),
        "HIGH": ("#b42318", "#fef3f2"),
    }
    foreground, background = styles[level]
    st.markdown(
        f'<span style="display:inline-block;background:{background};'
        f'color:{foreground};border-left:5px solid {foreground};'
        f'border-radius:8px;padding:8px 14px;font-weight:700;">{level}</span>',
        unsafe_allow_html=True,
    )


def format_result_age(timestamp):
    try:
        analyzed_at = datetime.fromisoformat(timestamp)
        if analyzed_at.tzinfo is None:
            analyzed_at = analyzed_at.replace(tzinfo=timezone.utc)
        seconds = max(0, int((datetime.now(timezone.utc) - analyzed_at).total_seconds()))
    except (TypeError, ValueError):
        return f"Saved at {timestamp}"

    if seconds < 60:
        age = "just now"
    elif seconds < 3600:
        age = f"{seconds // 60} min ago"
    elif seconds < 86400:
        age = f"{seconds // 3600} hr ago"
    else:
        age = f"{seconds // 86400} day(s) ago"
    return f"Updated {age} · {analyzed_at.astimezone().strftime('%Y-%m-%d %H:%M:%S')}"


def show_passenger_panel():
    st.title("Passenger Panel")
    st.caption("Choose a train and station to view the latest saved coach occupancy.")
    train_id = st.selectbox(
        "Select train",
        options=list(TRAINS),
        format_func=lambda value: TRAINS[value],
        key="passenger_train",
    )

    try:
        stations = get_train_stations(train_id)
    except DATABASE_ERRORS as error:
        st.error(f"Could not read the saved station list: {error}")
        return
    station_options = stations or [DEFAULT_STATION]
    station_name = st.selectbox("Select station", station_options)
    st.info(
        "Prototype results come from a previously uploaded video. They do not update live "
        "as a train reaches each station."
    )

    try:
        rows = get_latest_train_results(train_id, station_name=station_name)
        settings = get_train_settings(train_id, TRAINS[train_id])
    except DATABASE_ERRORS as error:
        st.error(f"Could not read the saved train results: {error}")
        return

    st.caption(f"Showing **{station_name}** · ")
    st.caption(
        f"Crowd thresholds: LOW ≤ {settings['low_threshold']} passengers · "
        f"MEDIUM ≤ {settings['medium_threshold']} · HIGH above that"
    )
    by_coach = {row["coach_number"]: row for row in rows}
    if len(by_coach) == len(COACH_NUMBERS):
        latest_time = max(row["analyzed_at"] for row in rows)
        st.caption(format_result_age(latest_time))
        st.caption("Latest analysis includes all six coaches.")
    elif by_coach:
        latest_time = max(row["analyzed_at"] for row in rows)
        st.caption(format_result_age(latest_time))
        st.info(
            f"The latest analysis includes {len(by_coach)} of 6 coaches. "
            "Other coaches are marked not analysed."
        )
    else:
        st.info("This train has no saved analysis yet. Ask an admin to analyse its coaches.")

    columns = st.columns(3)
    for coach_number in COACH_NUMBERS:
        row = by_coach.get(coach_number)
        with columns[(coach_number - 1) % len(columns)]:
            st.markdown('<div class="coach-card">', unsafe_allow_html=True)
            st.subheader(f"Coach {coach_number}")
            if row is None:
                st.caption("Passenger count: Not analysed")
                st.caption("Occupancy: Not available")
                st.caption("Crowd level: Not available")
            else:
                st.metric(
                    "Average passenger count",
                    f"{row['average_passenger_count']:.1f}",
                )
                if row["peak_passenger_count"] == 0 and row["average_passenger_count"] > 0:
                    st.caption("Peak count unavailable for this older result")
                else:
                    st.caption(f"Peak detected count: {row['peak_passenger_count']:.0f}")
                st.caption(f"{row['frames_processed']} frames analysed")
                st.caption(format_result_age(row["analyzed_at"]))
                occupancy = row["occupancy_percentage"]
                st.markdown(f"**Occupancy: {occupancy:.1f}%**")
                st.progress(min(max(occupancy / 100.0, 0.0), 1.0))
                render_level(row["crowd_level"])
            st.markdown("</div>", unsafe_allow_html=True)

    if rows:
        recommended = min(
            rows,
            key=lambda row: (
                row["occupancy_percentage"],
                row["peak_passenger_count"],
                row["average_passenger_count"],
            ),
        )
        scope = (
            "all six coaches"
            if len(by_coach) == len(COACH_NUMBERS)
            else f"the {len(by_coach)} analysed coaches"
        )
        st.success(
            f"Among {scope}, Coach {recommended['coach_number']} had the lowest estimated "
            f"occupancy ({recommended['occupancy_percentage']:.1f}%) in the uploaded videos. "
            f"Its average was {recommended['average_passenger_count']:.1f} people and its "
            f"peak detected count was {recommended['peak_passenger_count']:.0f}. "
            "This is a crowd comparison, not a live update or a promise of an available seat."
        )


def process_train_videos(
    train_id,
    station_name,
    direction,
    uploaded_videos,
    capacity,
    low_threshold,
    medium_threshold,
    confidence,
    analysis_mode,
):
    model_path = PROJECT_DIR / analysis_mode["model"]
    if not model_path.is_file():
        st.error(f"YOLO model file not found: {model_path}")
        return

    try:
        detector = load_detector(
            analysis_mode["model"],
            confidence,
            analysis_mode["image_size"],
        )
    except Exception as error:
        st.error(f"Could not load the YOLO model: {error}")
        return

    coaches = []
    records = []
    with tempfile.TemporaryDirectory(prefix="metro_coaches_") as temp_dir:
        try:
            for coach_number, uploaded_video in enumerate(uploaded_videos, start=1):
                extension = Path(uploaded_video.name).suffix.lower() or ".mp4"
                video_path = Path(temp_dir) / f"coach_{coach_number}{extension}"
                video_path.write_bytes(uploaded_video.getbuffer())
                capture, frame_count, _ = open_video(video_path)
                capture.release()
                coaches.append({
                    "coach_number": coach_number,
                    "filename": uploaded_video.name,
                    "video_path": video_path,
                    "capture": None,
                    "frame_count": frame_count,
                    "history": [],
                    "heatmap": None,
                    "last_frame": None,
                })
        except (OSError, IOError, ValueError) as error:
            for coach in coaches:
                if coach["capture"] is not None:
                    coach["capture"].release()
            st.error(
                f"Could not open all {len(uploaded_videos)} selected coach videos: {error}"
            )
            return

        st.subheader("Analysis in progress")
        st.caption(
            "Coaches are analysed one at a time. Later coaches wait in the queue."
        )
        status_columns = st.columns(3)
        status_areas = {}
        image_areas = {}
        for coach in coaches:
            with status_columns[(coach["coach_number"] - 1) % 3]:
                st.markdown(f"**Coach {coach['coach_number']}**")
                st.caption(coach["filename"])
                status_areas[coach["coach_number"]] = st.empty()
                image_areas[coach["coach_number"]] = st.empty()
                status_areas[coach["coach_number"]].caption("Waiting in queue")

        frame_stride = analysis_mode["frame_stride"]
        max_samples = analysis_mode["max_samples_per_coach"]
        for coach in coaches:
            coach["sample_stride"] = max(
                frame_stride, math.ceil(coach["frame_count"] / max_samples)
            )
        total_frames = sum(
            min(
                max_samples,
                max(1, math.ceil(coach["frame_count"] / coach["sample_stride"])),
            )
            for coach in coaches
        )
        processed_frames = 0
        progress = st.progress(0.0)
        progress_label = st.empty()
        analysis_error = None

        try:
            for coach_position, coach in enumerate(coaches, start=1):
                coach["capture"], _, _ = open_video(coach["video_path"])
                frame_number = 0
                status_areas[coach["coach_number"]].info(
                    f"Processing Coach {coach_position} of {len(coaches)}"
                )
                while True:
                    success, frame = coach["capture"].read()
                    if not success:
                        break
                    coach_stride = coach["sample_stride"]
                    should_process_frame = frame_number % coach_stride == 0
                    frame_number += 1
                    if not should_process_frame:
                        continue

                    if len(coach["history"]) >= max_samples:
                        break
                    show_preview = (
                        len(coach["history"]) % 10 == 0
                        or len(coach["history"]) == max_samples - 1
                    )
                    person_boxes, plotted_frame = detector.process_frame(
                        frame, draw=show_preview
                    )
                    passenger_count = len(person_boxes)
                    coach["history"].append(passenger_count)
                    if coach["heatmap"] is None:
                        heatmap_height = max(1, frame.shape[0] // 4)
                        heatmap_width = max(1, frame.shape[1] // 4)
                        coach["heatmap"] = np.zeros(
                            (heatmap_height, heatmap_width), dtype=np.float32
                        )
                    heatmap_height, heatmap_width = coach["heatmap"].shape
                    coach["last_frame"] = cv2.resize(
                        frame, (heatmap_width, heatmap_height)
                    )
                    for box in person_boxes:
                        x1, y1, x2, y2 = (
                            int(value) for value in box.xyxy[0].tolist()
                        )
                        cv2.circle(
                            coach["heatmap"],
                            ((x1 + x2) // 8, (y1 + y2) // 8),
                            radius=5,
                            color=1.0,
                            thickness=-1,
                        )

                    processed_frames += 1
                    if show_preview:
                        status_areas[coach["coach_number"]].caption(
                            f"Coach {coach_position}/{len(coaches)} · "
                            f"{len(coach['history'])} sampled frames"
                        )
                        image_areas[coach["coach_number"]].image(
                            cv2.cvtColor(plotted_frame, cv2.COLOR_BGR2RGB),
                            caption=(
                                f"Sample {len(coach['history'])} · source frame "
                                f"{frame_number} · {passenger_count} passengers"
                            ),
                            use_container_width=True,
                        )
                    if processed_frames % 10 == 0:
                        progress.progress(
                            min(processed_frames / total_frames, 1.0)
                        )
                        progress_label.caption(
                            f"Processed {processed_frames} of about {total_frames} "
                            "sampled frames."
                        )

                if not coach["history"]:
                    raise ValueError(
                        f"OpenCV could not decode any frames from Coach "
                        f"{coach['coach_number']} ('{coach['filename']}'). "
                        "Try exporting the video as MP4 (H.264) and upload it again."
                    )
                coach["capture"].release()
                coach["capture"] = None

                average_count = round(
                    sum(coach["history"]) / len(coach["history"]), 2
                )
                peak_count = max(coach["history"])
                occupancy = detector.calculate_occupancy(average_count, capacity)
                level = classify_crowd(
                    average_count, low_threshold, medium_threshold
                )
                records.append({
                    "coach_number": coach["coach_number"],
                    "average_passenger_count": average_count,
                    "peak_passenger_count": peak_count,
                    "occupancy_percentage": round(occupancy, 2),
                    "crowd_level": level,
                    "frames_processed": len(coach["history"]),
                })
                status_areas[coach["coach_number"]].success(
                    f"Complete · {len(coach['history'])} frames analysed"
                )
        except Exception as error:
            analysis_error = error
        finally:
            for coach in coaches:
                if coach["capture"] is not None:
                    coach["capture"].release()

        if analysis_error is not None:
            error_text = str(analysis_error)
            release_cached_detector()
            if any(
                marker in error_text.lower()
                for marker in ("alloc_cpu", "not enough memory", "out of memory")
            ):
                st.error(
                    "Analysis ran out of memory. No results were saved. Restart the app, "
                    "choose ‘Judge demo (fastest)’, and analyse fewer coaches per run."
                )
            else:
                st.error(f"Analysis failed. No results were saved: {analysis_error}")
            return

        progress.progress(1.0)
        try:
            analyzed_at = save_train_results(
                train_id,
                direction,
                capacity,
                low_threshold,
                medium_threshold,
                records,
                station_name=station_name,
            )
        except DATABASE_ERRORS as error:
            st.error(f"Could not save the analysis to SQLite: {error}")
            return

    st.success(
        f"All {len(coaches)} selected coaches analysed and saved at {analyzed_at}."
    )
    summary = pd.DataFrame(records)
    summary["coach_number"] = summary["coach_number"].map(
        lambda value: f"Coach {value}"
    )
    st.dataframe(
        summary.rename(columns={
            "coach_number": "Coach",
            "average_passenger_count": "Average passengers",
            "peak_passenger_count": "Peak detected passengers",
            "occupancy_percentage": "Occupancy (%)",
            "crowd_level": "Crowd level",
            "frames_processed": "Frames analysed",
        }),
        use_container_width=True,
        hide_index=True,
    )

    chart_data = pd.DataFrame({
        f"Coach {coach['coach_number']}": pd.Series(coach["history"])
        for coach in coaches
    })
    st.subheader("Passenger count by frame")
    st.line_chart(chart_data, use_container_width=True)

    heatmap_columns = st.columns(3)
    for index, coach in enumerate(coaches):
        density = cv2.GaussianBlur(coach["heatmap"], (0, 0), sigmaX=6)
        if density.max() == 0:
            normalized = np.zeros_like(density, dtype=np.uint8)
        else:
            normalized = cv2.normalize(
                density, None, 0, 255, cv2.NORM_MINMAX
            ).astype(np.uint8)
        colored = cv2.applyColorMap(normalized, cv2.COLORMAP_JET)
        alpha = normalized.astype(np.float32)[:, :, np.newaxis] / 255.0 * 0.65
        small_frame = coach["last_frame"]
        overlay = (
            small_frame.astype(np.float32) * (1 - alpha)
            + colored.astype(np.float32) * alpha
        ).astype(np.uint8)
        with heatmap_columns[index % 3]:
            st.caption(f"Coach {coach['coach_number']} density heatmap")
            st.image(
                cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB),
                use_container_width=True,
            )

    csv = summary.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download analysis CSV",
        csv,
        file_name=f"{train_id.lower()}_crowd_analysis.csv",
        mime="text/csv",
    )
    release_cached_detector()


def show_admin_panel():
    st.title("Admin Panel")
    st.caption("Configure one train and analyse coach videos for a station.")
    train_id = st.selectbox(
        "Select train to configure",
        options=list(TRAINS),
        format_func=lambda value: TRAINS[value],
        key="admin_train",
    )
    direction = TRAINS[train_id]
    st.subheader("Recent analysis history")
    try:
        history_rows = get_analysis_history(train_id, limit=180)
    except DATABASE_ERRORS as error:
        st.error(f"Could not load analysis history: {error}")
        history_rows = []
    if history_rows:
        history_frame = pd.DataFrame(history_rows)
        history_frame["peak_passenger_count"] = history_frame[
            "peak_passenger_count"
        ].where(history_frame["peak_passenger_count"] > 0)
        history_summary = (
            history_frame.groupby(["station_name", "analyzed_at"], as_index=False)
            .agg(
                coaches_analysed=("coach_number", "nunique"),
                average_passengers=("average_passenger_count", "mean"),
                peak_passengers=("peak_passenger_count", "max"),
            )
            .sort_values("analyzed_at", ascending=False)
            .head(20)
        )
        history_summary["analyzed_at"] = history_summary["analyzed_at"].map(format_result_age)
        history_summary = history_summary.rename(columns={
            "station_name": "Station",
            "analyzed_at": "Analysis time",
            "coaches_analysed": "Coaches analysed",
            "average_passengers": "Mean coach average",
            "peak_passengers": "Highest coach peak",
        })
        st.dataframe(history_summary, use_container_width=True, hide_index=True)
    else:
        st.caption("No analyses have been saved for this train yet.")

    station_name = st.text_input(
        "Station name",
        value=st.session_state.get(f"station_name_{train_id}", DEFAULT_STATION),
        key=f"station_name_{train_id}",
        help="Use the same station name each time to update that station’s results.",
    ).strip()
    if not station_name:
        st.error("Enter a station name before analysing videos.")

    try:
        settings = get_train_settings(train_id, direction)
    except DATABASE_ERRORS as error:
        st.error(f"Could not load train settings: {error}")
        return

    st.subheader("Coach capacity and crowd thresholds")
    capacity = st.number_input(
        "Capacity per coach (passengers)",
        min_value=1,
        max_value=1000,
        value=int(settings["capacity"]),
        step=1,
        key=f"capacity_{train_id}",
    )
    threshold_columns = st.columns(2)
    low_threshold = threshold_columns[0].number_input(
        "LOW passenger-count upper limit",
        min_value=0,
        max_value=1000,
        value=int(settings["low_threshold"]),
        step=1,
        key=f"low_threshold_{train_id}",
    )
    medium_threshold = threshold_columns[1].number_input(
        "MEDIUM passenger-count upper limit",
        min_value=0,
        max_value=1000,
        value=int(settings["medium_threshold"]),
        step=1,
        key=f"medium_threshold_{train_id}",
    )
    valid_thresholds = low_threshold < medium_threshold
    if not valid_thresholds:
        st.error("LOW passenger-count threshold must be less than MEDIUM.")

    if st.button("Save train settings", key=f"save_settings_{train_id}"):
        if not valid_thresholds:
            st.error("Correct the passenger-count thresholds before saving.")
        else:
            try:
                save_train_settings(
                    train_id,
                    direction,
                    capacity,
                    low_threshold,
                    medium_threshold,
                )
                st.success("Train capacity and passenger-count thresholds saved.")
            except DATABASE_ERRORS as error:
                st.error(f"Could not save train settings: {error}")

    st.divider()
    analysis_mode_name = st.selectbox(
        "Analysis speed",
        options=list(ANALYSIS_MODES),
        help=(
            "Judge demo uses YOLOv8n at 640px and samples at most 18 frames per coach. "
            "Balanced uses YOLOv8m at 960px and at most 60 samples per coach. "
            "Full detail uses YOLOv8m at 1280px and can take much longer."
        ),
    )
    selected_mode = ANALYSIS_MODES[analysis_mode_name]
    st.caption(
        f"This mode analyses at most {selected_mode['max_samples_per_coach']} sampled "
        "frames per coach; judge demo is the quickest option."
    )
    coach_count = st.number_input(
        "Number of coaches to analyse",
        min_value=1,
        max_value=6,
        value=1,
        step=1,
        help=(
            "For a quick demonstration, use 1 or 2 coaches. The Passenger Panel "
            "will mark coaches not included in the latest run as not analysed."
        ),
        key=f"coach_count_{train_id}",
    )
    coach_numbers = COACH_NUMBERS[:coach_count]
    st.subheader(f"Upload {coach_count} coach video{'s' if coach_count != 1 else ''}")
    st.write(f"Selected train: **{direction}**")
    uploaded_videos = []
    upload_columns = st.columns(min(3, coach_count))
    for coach_number in coach_numbers:
        with upload_columns[(coach_number - 1) % 3]:
            uploaded_video = st.file_uploader(
                f"Coach {coach_number} video",
                type=["mp4", "avi", "mov"],
                key=f"video_{train_id}_{coach_number}",
            )
            uploaded_videos.append(uploaded_video)
            if uploaded_video is not None:
                size_mb = uploaded_video.size / (1024 * 1024)
                st.caption(f"Ready: {uploaded_video.name} ({size_mb:.1f} MB)")

    all_uploaded = all(video is not None for video in uploaded_videos)
    if not all_uploaded:
        st.info(
            f"Upload all {coach_count} selected coach videos to enable analysis "
            f"({sum(video is not None for video in uploaded_videos)}/{coach_count} uploaded)."
        )

    if st.button(
        "Start Analysis",
        type="primary",
        use_container_width=True,
        disabled=not all_uploaded or not valid_thresholds or not station_name,
        key=f"start_analysis_{train_id}",
    ):
        process_train_videos(
            train_id,
            station_name,
            direction,
            uploaded_videos,
            capacity,
            low_threshold,
            medium_threshold,
            confidence=0.15,
            analysis_mode=ANALYSIS_MODES[analysis_mode_name],
        )


if panel == "Admin Panel":
    if cloud_database_url:
        if not admin_password:
            st.error("Admin access is locked. Add ADMIN_PASSWORD to the app's private secrets.")
        elif st.session_state.get("admin_authenticated"):
            show_admin_panel()
        else:
            st.title("Admin sign in")
            with st.form("admin_login"):
                entered_password = st.text_input("Admin password", type="password")
                submitted = st.form_submit_button("Sign in")
            if submitted:
                if hmac.compare_digest(entered_password, admin_password):
                    st.session_state["admin_authenticated"] = True
                    st.rerun()
                else:
                    st.error("That password didn't match.")
    else:
        show_admin_panel()
else:
    show_passenger_panel()


