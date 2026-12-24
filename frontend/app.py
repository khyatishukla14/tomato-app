"""
Tomato Leaf Disease Detector - Main Application

A desktop app for detecting tomato leaf diseases from images.
Built with Python 3.10+, Tkinter, and Pillow.
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import threading
import os
from pathlib import Path
from datetime import datetime
from typing import Optional
import sys

from PIL import Image, ImageTk

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import model
import db



class App:
    """Main application class for Tomato Leaf Disease Detector."""

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Tomato Leaf Disease Detector")
        self.root.geometry("860x560")
        self.root.minsize(800, 500)

        # Theme
        style = ttk.Style()
        style.theme_use("clam")

        # State
        self.current_image_path: Optional[str] = None
        self.preview_photo: Optional[ImageTk.PhotoImage] = None
        self.history_thumb_photo: Optional[ImageTk.PhotoImage] = None

        # Initialize database
        db.init_db()

        # Load model (sets model.DEMO_MODE)
        model.load()

        # Build UI
        self._build_ui()

        # Set initial status
        if model.DEMO_MODE:
            self.status_var.set(
                "Demo mode: no model file found, predictions are fake."
            )
        else:
            self.status_var.set("Model loaded.")

        # Populate history on startup
        self._refresh_history()

    def _build_ui(self) -> None:
        """Build the complete user interface."""
        # Main container
        main_frame = ttk.Frame(self.root, padding=10)
        main_frame.pack(fill=tk.BOTH, expand=True)

        # Notebook with two tabs
        self.notebook = ttk.Notebook(main_frame)
        self.notebook.pack(fill=tk.BOTH, expand=True)

        # Bind tab change event
        self.notebook.bind("<<NotebookTabChanged>>", self._on_tab_changed)

        # --- Detect Tab ---
        self.detect_tab = ttk.Frame(self.notebook, padding=10)
        self.notebook.add(self.detect_tab, text="Detect")
        self._build_detect_tab()

        # --- History Tab ---
        self.history_tab = ttk.Frame(self.notebook, padding=10)
        self.notebook.add(self.history_tab, text="History")
        self._build_history_tab()

        # --- Status Bar ---
        self.status_var = tk.StringVar(value="Ready")
        status_bar = ttk.Label(
            self.root, textvariable=self.status_var, relief="sunken", anchor="w", padding=5
        )
        status_bar.pack(fill=tk.X, side=tk.BOTTOM, padx=10, pady=(0, 10))

    def _build_detect_tab(self) -> None:
        """Build the Detect tab UI."""
        # Configure grid
        self.detect_tab.columnconfigure(0, weight=0, minsize=340)
        self.detect_tab.columnconfigure(1, weight=1)
        self.detect_tab.rowconfigure(0, weight=1)

        # Left side: Image Preview
        left_frame = ttk.LabelFrame(self.detect_tab, text="Image Preview", padding=10)
        left_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        left_frame.rowconfigure(0, weight=1)
        left_frame.columnconfigure(0, weight=1)

        self.preview_label = ttk.Label(
            left_frame,
            text="No image selected",
            anchor="center",
            font=("Segoe UI", 11),
            foreground="gray"
        )
        self.preview_label.grid(row=0, column=0, sticky="nsew")

        # Right side: Controls and Results
        right_frame = ttk.Frame(self.detect_tab)
        right_frame.grid(row=0, column=1, sticky="nsew")
        right_frame.columnconfigure(0, weight=1)

        # Title and hint
        title_label = ttk.Label(
            right_frame,
            text="Tomato Leaf Disease Detector",
            font=("Segoe UI", 16, "bold")
        )
        title_label.grid(row=0, column=0, sticky="w", pady=(0, 5))

        hint_label = ttk.Label(
            right_frame,
            text="Select a tomato leaf image and click Predict to identify the disease.",
            font=("Segoe UI", 10),
            foreground="gray",
            wraplength=400
        )
        hint_label.grid(row=1, column=0, sticky="w", pady=(0, 15))

        # Buttons frame
        btn_frame = ttk.Frame(right_frame)
        btn_frame.grid(row=2, column=0, sticky="ew", pady=(0, 15))
        btn_frame.columnconfigure(0, weight=1)
        btn_frame.columnconfigure(1, weight=1)

        self.choose_btn = ttk.Button(
            btn_frame,
            text="Choose Image",
            command=self._choose_image
        )
        self.choose_btn.grid(row=0, column=0, sticky="ew", padx=(0, 5))

        self.predict_btn = ttk.Button(
            btn_frame,
            text="Predict",
            command=self._start_prediction,
            state=tk.DISABLED
        )
        self.predict_btn.grid(row=0, column=1, sticky="ew", padx=(5, 0))

        # Prediction result
        result_frame = ttk.LabelFrame(right_frame, text="Prediction", padding=10)
        result_frame.grid(row=3, column=0, sticky="ew", pady=(0, 10))
        result_frame.columnconfigure(0, weight=1)

        self.prediction_label = ttk.Label(
            result_frame,
            text="—",
            font=("Segoe UI", 18, "bold"),
            anchor="center"
        )
        self.prediction_label.grid(row=0, column=0, sticky="ew", pady=(0, 5))

        self.confidence_label = ttk.Label(
            result_frame,
            text="Confidence: —",
            font=("Segoe UI", 12),
            anchor="center"
        )
        self.confidence_label.grid(row=1, column=0, sticky="ew", pady=(0, 10))

        # Confidence progress bar
        self.confidence_progress = ttk.Progressbar(
            result_frame,
            orient="horizontal",
            length=300,
            mode="determinate",
            maximum=100
        )
        self.confidence_progress.grid(row=2, column=0, sticky="ew", pady=(0, 10))

        # Warning label (hidden by default)
        self.warning_label = ttk.Label(
            result_frame,
            text="Low confidence. Try a clearer, well-lit photo of a single leaf.",
            font=("Segoe UI", 9),
            foreground="orange",
            anchor="center",
            wraplength=350
        )
        self.warning_label.grid(row=3, column=0, sticky="ew")
        self.warning_label.grid_remove()  # Hide initially

    def _build_history_tab(self) -> None:
        """Build the History tab UI."""
        # Configure grid
        self.history_tab.columnconfigure(0, weight=1)
        self.history_tab.columnconfigure(1, weight=0, minsize=280)
        self.history_tab.rowconfigure(0, weight=1)

        # Left side: Treeview
        left_frame = ttk.Frame(self.history_tab)
        left_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        left_frame.rowconfigure(0, weight=1)
        left_frame.columnconfigure(0, weight=1)

        # Treeview with scrollbar
        tree_frame = ttk.Frame(left_frame)
        tree_frame.grid(row=0, column=0, sticky="nsew")
        tree_frame.rowconfigure(0, weight=1)
        tree_frame.columnconfigure(0, weight=1)

        columns = ("id", "datetime", "image", "prediction", "confidence")
        self.history_tree = ttk.Treeview(
            tree_frame,
            columns=columns,
            show="headings",
            selectmode="browse"
        )
        self.history_tree.grid(row=0, column=0, sticky="nsew")

        # Configure columns
        self.history_tree.heading("id", text="ID")
        self.history_tree.heading("datetime", text="Date/Time")
        self.history_tree.heading("image", text="Image")
        self.history_tree.heading("prediction", text="Prediction")
        self.history_tree.heading("confidence", text="Confidence")

        self.history_tree.column("id", width=50, anchor="center", stretch=False)
        self.history_tree.column("datetime", width=160, anchor="center", stretch=False)
        self.history_tree.column("image", width=180, anchor="w")
        self.history_tree.column("prediction", width=180, anchor="w")
        self.history_tree.column("confidence", width=100, anchor="center", stretch=False)

        # Scrollbar
        scrollbar = ttk.Scrollbar(tree_frame, orient="vertical", command=self.history_tree.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.history_tree.configure(yscrollcommand=scrollbar.set)

        # Buttons frame
        btn_frame = ttk.Frame(left_frame)
        btn_frame.grid(row=1, column=0, sticky="ew", pady=(10, 0))

        self.refresh_btn = ttk.Button(
            btn_frame,
            text="Refresh",
            command=self._refresh_history
        )
        self.refresh_btn.pack(side=tk.LEFT, padx=(0, 5))

        self.delete_btn = ttk.Button(
            btn_frame,
            text="Delete Selected",
            command=self._delete_selected
        )
        self.delete_btn.pack(side=tk.LEFT)

        # Right side: Thumbnail preview
        right_frame = ttk.LabelFrame(self.history_tab, text="Selected Image", padding=10)
        right_frame.grid(row=0, column=1, sticky="nsew")
        right_frame.rowconfigure(0, weight=1)
        right_frame.columnconfigure(0, weight=1)

        self.history_thumb_label = ttk.Label(
            right_frame,
            text="Select a row to preview",
            anchor="center",
            font=("Segoe UI", 10),
            foreground="gray"
        )
        self.history_thumb_label.grid(row=0, column=0, sticky="nsew")

        # Bind selection event
        self.history_tree.bind("<<TreeviewSelect>>", self._on_history_select)

    def _choose_image(self) -> None:
        """Open file dialog to choose an image."""
        file_path = filedialog.askopenfilename(
            title="Select Tomato Leaf Image",
            filetypes=[
                ("Image Files", "*.jpg *.jpeg *.png"),
                ("JPEG Files", "*.jpg *.jpeg"),
                ("PNG Files", "*.png"),
                ("All Files", "*.*")
            ]
        )
        if file_path:
            self._load_image_preview(file_path)

    def _load_image_preview(self, image_path: str) -> None:
        """Load and display the selected image in the preview area."""
        try:
            img = Image.open(image_path)
            # Verify it's a valid image
            img.verify()
            # Reopen after verify
            img = Image.open(image_path)
        except Exception as e:
            messagebox.showerror("Invalid Image", f"Could not open image:\n{e}")
            return

        # Resize for preview (max 320x320, keep aspect ratio)
        max_size = (320, 320)
        img.thumbnail(max_size, Image.Resampling.LANCZOS)

        # Convert to PhotoImage
        self.preview_photo = ImageTk.PhotoImage(img)
        self.preview_label.configure(image=self.preview_photo, text="")
        self.current_image_path = image_path
        self.predict_btn.configure(state=tk.NORMAL)

        # Reset prediction display
        self.prediction_label.configure(text="—")
        self.confidence_label.configure(text="Confidence: —")
        self.confidence_progress["value"] = 0
        self.warning_label.grid_remove()

    def _start_prediction(self) -> None:
        """Start prediction in a background thread."""
        if not self.current_image_path:
            return

        self.predict_btn.configure(state=tk.DISABLED)
        self.choose_btn.configure(state=tk.DISABLED)
        self.status_var.set("Predicting...")

        # Reset UI
        self.prediction_label.configure(text="—")
        self.confidence_label.configure(text="Confidence: —")
        self.confidence_progress["value"] = 0
        self.warning_label.grid_remove()

        # Run prediction in background thread
        thread = threading.Thread(
            target=self._run_prediction,
            args=(self.current_image_path,),
            daemon=True
        )
        thread.start()

    def _run_prediction(self, image_path: str) -> None:
        """Run model prediction in background thread."""
        try:
            display_label, confidence = model.predict(image_path)
            # Schedule UI update on main thread
            self.root.after(0, self._on_prediction_complete, display_label, confidence, None)
        except Exception as e:
            self.root.after(0, self._on_prediction_complete, None, None, str(e))

    def _on_prediction_complete(
        self,
        display_label: Optional[str],
        confidence: Optional[float],
        error: Optional[str]
    ) -> None:
        """Handle prediction completion on main thread."""
        self.predict_btn.configure(state=tk.NORMAL)
        self.choose_btn.configure(state=tk.NORMAL)

        if error:
            self.status_var.set("Prediction failed")
            messagebox.showerror("Prediction Error", f"Failed to predict:\n{error}")
            return

        # Update UI with results
        self.prediction_label.configure(text=display_label)
        conf_percent = confidence * 100
        self.confidence_label.configure(text=f"Confidence: {conf_percent:.1f}%")
        self.confidence_progress["value"] = conf_percent

        # Show/hide warning based on confidence
        if confidence < 0.60:
            self.warning_label.grid()
        else:
            self.warning_label.grid_remove()

        # Save to database
        try:
            db.add_prediction(self.current_image_path, display_label, confidence)
            self.status_var.set(f"Predicted: {display_label} ({conf_percent:.1f}%) - Saved to history")
            # Refresh history if we're on that tab
            if self.notebook.index(self.notebook.select()) == 1:
                self._refresh_history()
        except Exception as e:
            self.status_var.set("Prediction complete (failed to save)")
            messagebox.showerror("Database Error", f"Failed to save prediction:\n{e}")

    def _refresh_history(self) -> None:
        """Refresh the history treeview with all predictions."""
        # Clear existing items
        for item in self.history_tree.get_children():
            self.history_tree.delete(item)

        # Fetch predictions
        try:
            predictions = db.get_all_predictions()
        except Exception as e:
            messagebox.showerror("Database Error", f"Failed to load history:\n{e}")
            return

        # Populate treeview
        for pred in predictions:
            pred_id, created_at, image_path, predicted, confidence = pred
            # Format datetime for display
            try:
                dt = datetime.fromisoformat(created_at)
                formatted_dt = dt.strftime("%Y-%m-%d %H:%M:%S")
            except Exception:
                formatted_dt = created_at

            # Image filename only
            image_name = Path(image_path).name

            # Confidence as percentage
            conf_str = f"{confidence * 100:.1f}%"

            self.history_tree.insert(
                "",
                tk.END,
                iid=str(pred_id),
                values=(pred_id, formatted_dt, image_name, predicted, conf_str)
            )

        # Clear thumbnail
        self.history_thumb_label.configure(image="", text="Select a row to preview")
        self.history_thumb_photo = None

    def _on_history_select(self, event: tk.Event) -> None:
        """Handle selection change in history treeview."""
        selection = self.history_tree.selection()
        if not selection:
            return

        item_id = selection[0]
        item = self.history_tree.item(item_id)
        values = item["values"]

        if not values:
            return

        # values: (id, datetime, image_name, prediction, confidence)
        image_name = values[2]

        # Find the full path from database
        try:
            predictions = db.get_all_predictions()
            image_path = None
            for pred in predictions:
                if str(pred[0]) == item_id:
                    image_path = pred[2]
                    break
        except Exception:
            image_path = None

        if image_path and Path(image_path).exists():
            self._show_history_thumbnail(image_path)
        else:
            self.history_thumb_label.configure(image="", text="Image file not found")
            self.history_thumb_photo = None

    def _show_history_thumbnail(self, image_path: str) -> None:
        """Display a thumbnail of the saved image."""
        try:
            img = Image.open(image_path)
            img.thumbnail((240, 240), Image.Resampling.LANCZOS)
            self.history_thumb_photo = ImageTk.PhotoImage(img)
            self.history_thumb_label.configure(image=self.history_thumb_photo, text="")
        except Exception:
            self.history_thumb_label.configure(image="", text="Image file not found")
            self.history_thumb_photo = None

    def _delete_selected(self) -> None:
        """Delete the selected prediction from history."""
        selection = self.history_tree.selection()
        if not selection:
            messagebox.showinfo("No Selection", "Please select a row to delete.")
            return

        item_id = selection[0]
        item = self.history_tree.item(item_id)
        values = item["values"]

        if not values:
            return

        pred_id = values[0]
        image_name = values[2]

        # Confirm deletion
        if not messagebox.askyesno(
            "Confirm Delete",
            f"Delete prediction #{pred_id} ({image_name})?\nThis will also remove the saved image file."
        ):
            return

        try:
            deleted = db.delete_prediction(int(pred_id))
            if deleted:
                self._refresh_history()
                self.status_var.set(f"Deleted prediction #{pred_id}")
            else:
                messagebox.showerror("Error", "Prediction not found in database.")
        except Exception as e:
            messagebox.showerror("Database Error", f"Failed to delete:\n{e}")

    def _on_tab_changed(self, event: tk.Event) -> None:
        """Handle tab change event."""
        # If switching to History tab, refresh
        if self.notebook.index(self.notebook.select()) == 1:
            self._refresh_history()


def main() -> None:
    """Application entry point."""
    root = tk.Tk()
    app = App(root)
    root.mainloop()


if __name__ == "__main__":
    main()