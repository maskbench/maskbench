# MaskBench dashboard

Open `index.html` in a modern desktop browser (Chrome, Edge, Firefox, or Safari). No build, server, dependencies, or internet connection required.

Click **Choose output folder** and select either a single benchmark run or the parent output folder. If the browser asks to upload the folder, this is its standard folder-picker wording: this dashboard only uses local files and sends nothing over the network.

The dashboard matches MaskBench’s output layout:

```text
output/
  dataset-YYYYMMDD-HHMMSS/
    renderings/
      video_name/
        video_name_Model.mp4
    plots/
      *.png
      result_table.csv
```

- Select a run, then a source video to compare named processed videos in a grid.
- Open **Plots** to browse images and click through to full-size versions.
- Open **Results** to select a CSV, filter rows, sort columns, or download the original file.
- Re-select the folder after MaskBench writes new files. Browser folder selections are snapshots and are not saved across reloads.

MP4 playback depends on browser codec support; MaskBench’s final H.264 renderings should play in modern browsers. Other image and CSV files are also recognized. Select the run root (rather than only its `plots` or `renderings` subfolder) to see all three sections together. Configuration, pose JSON, hidden files, and `.env` files are ignored.

The video view uses two rows and three columns with shared Play/Pause and seek controls. Videos are muted for comparison. Selecting a source video scrolls the video view into the screen; scroll up for folder/run navigation. More than six renderings can be reached by scrolling inside the grid. Playback starts together but is not frame-locked.
