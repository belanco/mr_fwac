from pathlib import Path

# Debug
from edge import web_debug_view
# Edge (Stateless Function Modules)
from edge import image_processor
from edge import plate_detector
# Edge (Classes)
from edge.camera import Camera
from edge.plate_registry import PlateRegistry
# Core
from shared.config import Config
from shared.db import Database
from shared.plate import Plate


# Monitoring
# from shared.logger import Logger


def main() -> None:
    # Initialize components
    config = Config(verbose=True)
    camera = Camera(config.camera)
    plate_registry = PlateRegistry(config.plate_registry)
    database = Database(config.database)
    # battery = BatteryManager(config.battery)
    # logger = Logger(config.logger)

    # Debug
    debug_server = web_debug_view.start_server(port=8080)

    # location of image outputs
    crops_dir = config.base_dir / "data" / "processed" / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)  # Make the directory in case it doesn't exist

    # Load lightweight NCNN plate detector once at startup
    plate_model = plate_detector.load_model(
        config.plate_detector, verbose=config.verbose
    )
    # logger.info("Starting MR. FWAC edge capture node")

    try:
        camera.start()
        # battery.start()

        while camera.is_running():
            # Capture frame
            frame = camera.capture()
            if frame is None:
                # Break cleanly at EOF when reading from a video file
                if isinstance(config.camera.source, (str, Path)):
                    break
                continue  # Need to continue, camera can occasionally miss frames

            # Detect & track plates across frames. Returns a list of PlateDetection objects.
            detections = plate_detector.detect_plates(
                model=plate_model,
                frame=frame,
                config=config.plate_detector,
                verbose=config.verbose,
            )

            # Promote stabilized plates (returns TrackedPlate objects with best_crop in RAM)
            confirmed_tracks = plate_registry.update(detections, frame)

            # Debug
            if debug_server is not None:
                web_debug_view.push_debug_frame(frame, detections, plate_registry)

            for tracked in confirmed_tracks:
                # Process & save best crop to disk (resize/compress/sharpen)
                crop_path = image_processor.save_plate_crop(
                    tracked=tracked,
                    output_dir=crops_dir,
                    config=config.image_processor,
                )
                # Free NumPy crop buffer from RAM
                tracked.best_crop = None

                # Construct lightweight shared Plate record (no NumPy arrays)
                plate = Plate(
                    plate_id=tracked.plate_id,
                    crop_path=str(crop_path),
                    status="pending",
                )

                print(plate)

                # Persist pending capture for the external worker
                database.save_plate(plate)

    except KeyboardInterrupt:
        pass
        # logger.info("Shutdown requested")

    except Exception as error:
        # logger.error(f"Application error: {error}")
        raise

    finally:
        camera.stop()
        database.close()
        # logger.info("MR. FWAC edge capture node stopped")


if __name__ == "__main__":
    main()
