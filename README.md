# Metro Crowd Management

A Streamlit prototype that estimates crowd levels in metro coaches from uploaded prerecorded videos. Admins analyse a train and station; passengers can compare the latest saved coach estimates and analysis time.

## What the prototype does

- Detects people in sampled video frames with YOLOv8.
- Calculates average and peak detected counts and estimated occupancy per coach.
- Saves the latest result by train and station, plus analysis history.
- Recommends the coach with the lowest estimated occupancy among analysed coaches.

Results are estimates from uploaded clips. They are not live camera readings and do not guarantee a free seat.

## Run locally

1. Install a current Python version and the packages in `requirements.txt`.
2. Keep `yolov8n.pt` in the project root.
3. Run `python -m streamlit run app.py` from this folder.

Without a cloud database secret, the app uses SQLite at `RESULTS/metro_crowd.sqlite3`.

## Deploy as a shared web app

The hosted app uses PostgreSQL when `DATABASE_URL` is configured in Streamlit secrets. The PostgreSQL tables are created automatically on first use. Without that secret, the app uses local SQLite.

1. Put the project in a GitHub repository. Include `app.py`, `DETECTION/`, `UTILS/`, `requirements.txt`, `.streamlit/config.toml`, and `yolov8n.pt`.
2. Do not upload videos, SQLite files, `yolov8m.pt`, or any credentials. `.gitignore` excludes these local files.
3. Create a PostgreSQL database with a trusted provider and copy its connection URL.
4. Deploy the GitHub repository through [Streamlit Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy), using `app.py` as the entry point.
5. In the app's deployment secrets, set:

   ```toml
   DATABASE_URL = "postgresql://..."
ADMIN_PASSWORD = "choose-a-long-private-password"
   ```

   Keep both values private. Do not put them in GitHub or share them in chat. The cloud Admin Panel is password-protected; passengers can still view saved results.

6. Open the deployed URL, analyse a short sample clip, then check that the Passenger Panel can read the saved result.

The hosted version offers the YOLOv8n analysis modes to keep its memory use lower. Local mode also offers larger models.

## Expo demo

Use the fastest mode and one or two short coach clips. Analyse them before the presentation, then show the passenger comparison and its timestamp. Describe the system as prerecorded-video analysis; live camera feeds and automatic station updates are future work.
