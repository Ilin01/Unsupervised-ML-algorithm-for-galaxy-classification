"""
Catalogue input for the pipeline: one ``.csv``, or one or more ``.npz`` files.

The input can be given as a single path, a list/tuple of paths, a glob pattern
(e.g. ``'/data/cats/*.npz'``) or a directory (all ``.npz`` files inside it).
Files are always read and filtered one at a time, so only one full file is in
memory at once.

Two ways of loading are offered:

* ``load_and_filter_catalog`` - all 1-D columns of the selected rows, as one
  DataFrame (used by ``mode='full'``; for a single file this is exactly the
  table the pipeline has always used).
* ``build_catalogue_index`` - only the few columns needed to batch and label
  the galaxies, plus the file number and row number of every selected galaxy
  (used by ``mode='train_and_predict'``). ``materialize_rows`` later reads the
  full rows of just a chosen subset (the training sample).
"""
import glob
import os

import numpy as np
import pandas as pd

# A catalog_path string containing any of these is treated as a glob pattern.
GLOB_CHARS = ('*', '?', '[')


def resolve_catalog_paths(catalog_path):
    """Return the list of catalogue files described by ``catalog_path``.

    Accepts a file path, a list/tuple of paths, a glob pattern or a directory
    (every ``*.npz`` inside it, sorted by name). Files named more than once are
    only used once. Several files must all be ``.npz``.
    """
    if catalog_path is None:
        raise FileNotFoundError("No catalogue given (catalog_path is None).")
    items = list(catalog_path) if isinstance(catalog_path, (list, tuple)) else [catalog_path]

    files = []
    for item in items:
        item = os.fspath(item)
        if os.path.isdir(item):
            found = sorted(glob.glob(os.path.join(item, '*.npz')))
        elif any(c in item for c in GLOB_CHARS):
            found = sorted(glob.glob(item))
        elif os.path.exists(item):
            found = [item]
        else:
            raise FileNotFoundError(f"Catalogue file not found: {item}")
        if not found:
            raise FileNotFoundError(f"No catalogue files found for: {item}")
        files += found

    # dict.fromkeys removes duplicates while keeping the first-seen order.
    files = list(dict.fromkeys(os.path.abspath(f) for f in files))
    for f in files:
        ext = os.path.splitext(f)[1].lower()
        if ext not in ('.csv', '.npz'):
            raise ValueError(f"Unsupported catalogue extension '{ext}' ({f}). Please provide .csv or .npz files.")
        if ext == '.csv' and len(files) > 1:
            raise ValueError("Several catalogue files were given; they must all be .npz files.")
    return files


def _read_table(path, columns=None):
    """One catalogue file as a DataFrame of its 1-D columns.

    For ``.npz`` files every 1-D array becomes a column (arrays with any other
    number of dimensions are ignored). With ``columns`` set, only those columns
    are read (missing ones are left out); an ``.npz`` stores each column
    separately, so the others are never loaded.
    """
    if path.lower().endswith('.csv'):
        if columns is None:
            return pd.read_csv(path)
        wanted = set(columns)
        return pd.read_csv(path, usecols=lambda c: c in wanted)

    # allow_pickle is needed for object-dtype (e.g. string) columns.
    with np.load(path, allow_pickle=True) as data:
        keys = data.files if columns is None else [c for c in columns if c in data.files]
        table = {}
        for key in keys:
            arr = data[key]
            if arr.ndim == 1:
                table[key] = arr
            del arr
    return pd.DataFrame(table)


def _column_names(path):
    """All column names of a catalogue file (for error messages)."""
    if path.lower().endswith('.csv'):
        return list(pd.read_csv(path, nrows=0).columns)
    with np.load(path, allow_pickle=True) as data:
        return list(data.files)


def _normalise_names(df, id_col, tile_col, source):
    """Copy the ID / tile columns to the names the later stages rely on.

    The original columns are kept, so the output catalogue still has them
    under the user's names as well.
    """
    if id_col not in df.columns:
        raise KeyError(f"ID column '{id_col}' not found in catalogue columns of {source}: {list(df.columns)}")
    if id_col != 'object_id':
        df['object_id'] = df[id_col]
    if tile_col is not None and tile_col in df.columns and tile_col != 'tile_index':
        df['tile_index'] = df[tile_col]
    return df


def _apply_cuts(df, id_col, tile_col, mass_col, z_col, quality_flag_col, quality_flag_val,
                mass_min, mass_max, z_min, z_max, source):
    """Apply the selection cuts to one file's rows. The index keeps the original
    row numbers of the file.

    The index is not reset here on purpose: ``build_catalogue_index`` stores
    it as ``catalog_row`` so a galaxy's full row can be re-read later.
    """
    df = _normalise_names(df, id_col, tile_col, source)

    # --- Robust check: only filter by quality flag if the column is provided ---
    if quality_flag_col is not None and quality_flag_val is not None:
        if quality_flag_col not in df.columns:
            raise KeyError(f"Quality flag column '{quality_flag_col}' not found in catalogue {source}.")
        df = df.loc[df[quality_flag_col] == quality_flag_val]

    # Apply stellar mass cuts (both bounds inclusive)
    if mass_col is not None and (mass_min is not None or mass_max is not None):
        if mass_col not in df.columns:
            raise KeyError(f"Stellar mass column '{mass_col}' not found in catalogue {source}.")
        if mass_min is not None:
            df = df.loc[df[mass_col] >= mass_min]
        if mass_max is not None:
            df = df.loc[df[mass_col] <= mass_max]

    # Apply redshift cuts (lower bound inclusive, upper bound exclusive)
    if z_col is not None and (z_min is not None or z_max is not None):
        if z_col not in df.columns:
            raise KeyError(f"Redshift column '{z_col}' not found in catalogue {source}.")
        if z_min is not None:
            df = df.loc[df[z_col] >= z_min]
        if z_max is not None:
            df = df.loc[df[z_col] < z_max]

    return df


def _drop_duplicate_ids(df, n_files):
    """With several files, the same galaxy may appear in more than one of them
    (e.g. overlapping tiles). Keep its first appearance only."""
    if n_files < 2:
        return df
    dup = df['object_id'].duplicated(keep='first')
    n_dup = int(dup.sum())
    if n_dup:
        print(f"WARNING: {n_dup} galaxies appear in more than one catalogue file; keeping the first copy of each.")
        df = df.loc[~dup].reset_index(drop=True)
    return df


def load_and_filter_catalog(catalog_path, id_col='object_id', tile_col='tile_index',
                            mass_col=None, z_col=None, quality_flag_col=None,
                            quality_flag_val=None, mass_min=None, mass_max=None,
                            z_min=None, z_max=None):
    """Load one or more catalogue files and apply the selection cuts.

    Parameters
    ----------
    catalog_path : str, list or tuple
        A ``.csv`` or ``.npz`` file, a list/tuple of ``.npz`` files, a glob
        pattern or a directory of ``.npz`` files. For ``.npz`` files every
        1-D array stored in the archive becomes a column; arrays with any
        other number of dimensions are ignored.
    id_col : str
        Column holding the object IDs (must match the cutout file names).
        It is copied to a column called ``object_id`` if named differently,
        because the later stages always refer to ``object_id``.
    tile_col : str or None
        Column holding the tile index of each object, used to find cutouts
        stored in ``tile_<index>/`` sub-folders. Copied to ``tile_index`` if
        named differently. ``None`` means cutouts are in a flat folder.
    mass_col, z_col : str or None
        Stellar-mass and redshift columns used for the cuts.
    quality_flag_col, quality_flag_val : str or None
        If both are given, only rows with ``quality_flag_col == quality_flag_val``
        are kept (e.g. a resolved/star-galaxy flag).
    mass_min, mass_max : float or None
        Inclusive stellar-mass bounds; ``None`` disables that bound.
    z_min, z_max : float or None
        Redshift bounds, applied as ``z_min <= z < z_max``; ``None`` disables.

    Returns
    -------
    pandas.DataFrame
        The filtered rows of all files (in file order) with a fresh 0..N-1
        index. With several files, a galaxy listed in more than one file is
        kept once. Columns missing from some files are filled with NaN.
    """
    files = resolve_catalog_paths(catalog_path)
    parts = []
    for path in files:
        df = _read_table(path)
        n_rows = len(df)
        df = _apply_cuts(df, id_col, tile_col, mass_col, z_col, quality_flag_col, quality_flag_val,
                         mass_min, mass_max, z_min, z_max, path).reset_index(drop=True)
        if len(files) > 1:
            print(f"  catalogue {os.path.basename(path)}: {len(df)} of {n_rows} rows selected")
        parts.append(df)
        del df

    if len(parts) == 1:
        return parts[0]
    out = pd.concat(parts, ignore_index=True)
    del parts
    return _drop_duplicate_ids(out, len(files))


def build_catalogue_index(catalog_path, ra_col, id_col='object_id', tile_col='tile_index',
                          mass_col=None, z_col=None, quality_flag_col=None,
                          quality_flag_val=None, mass_min=None, mass_max=None,
                          z_min=None, z_max=None):
    """Light-weight table of every selected galaxy across all catalogue files.

    Only the ID, tile, RA, cut columns and quality flag are read from each
    file. The result has one row per selected galaxy with the columns
    ``object_id``, ``tile_index`` (if ``tile_col`` is set), ``RA`` (float64),
    the mass and redshift columns (if set), ``catalog_file`` (position of the
    file in the returned list) and ``catalog_row`` (row number inside it).

    Returns ``(files, index)``.
    """
    files = resolve_catalog_paths(catalog_path)
    # Only these columns are read from each file (None entries dropped), which
    # keeps the index small even for catalogues with hundreds of columns.
    wanted = [c for c in dict.fromkeys((id_col, tile_col, ra_col, mass_col, z_col, quality_flag_col)) if c]
    extra_cols = [c for c in dict.fromkeys((mass_col, z_col)) if c]

    parts = []
    for file_no, path in enumerate(files):
        df = _read_table(path, wanted)
        if ra_col not in df.columns:
            names = _column_names(path)
            hints = [n for n in names if 'ra' in n.lower() or 'right' in n.lower()]
            raise KeyError(f"RA column '{ra_col}' not found in catalogue {path}. "
                           f"Columns that may hold RA: {hints or names}")
        n_rows = len(df)
        df = _apply_cuts(df, id_col, tile_col, mass_col, z_col, quality_flag_col, quality_flag_val,
                         mass_min, mass_max, z_min, z_max, path)

        part = {
            'object_id': df['object_id'].to_numpy(),
            'catalog_file': np.full(len(df), file_no, dtype=np.int32),
            'catalog_row': df.index.to_numpy(dtype=np.int64),
        }
        if tile_col is not None and 'tile_index' in df.columns:
            part['tile_index'] = df['tile_index'].to_numpy()
        # RA is always stored as float64 under the name 'RA'; unparsable values
        # become NaN (such galaxies are put in one extra batch at prediction).
        part['RA'] = pd.to_numeric(df[ra_col], errors='coerce').to_numpy(dtype=np.float64)
        for c in extra_cols:
            if c in df.columns:
                part[c] = df[c].to_numpy()
        parts.append(pd.DataFrame(part))
        print(f"  catalogue {os.path.basename(path)}: {len(df)} of {n_rows} rows selected")
        del df, part

    index = parts[0] if len(parts) == 1 else pd.concat(parts, ignore_index=True)
    del parts
    return files, _drop_duplicate_ids(index, len(files))


def sample_training_rows(n_total, train_subset_size, subset_seed):
    """Sorted positions of a random training sample drawn from all ``n_total``
    selected galaxies (across all files). Returns every position if the sample
    would be at least as large as the pool."""
    if train_subset_size is None or int(train_subset_size) >= n_total:
        return np.arange(n_total)
    # Drawn without replacement and sorted, so the rows are read in file order.
    rng = np.random.default_rng(subset_seed)
    return np.sort(rng.choice(n_total, size=int(train_subset_size), replace=False))


def materialize_rows(files, index_rows, id_col='object_id', tile_col='tile_index'):
    """Full catalogue rows (all 1-D columns) of the galaxies in ``index_rows``.

    ``index_rows`` is a slice of the table from ``build_catalogue_index``. Each
    file is opened once and only its chosen rows are kept. Rows come back in
    file order, then row order, with a fresh 0..N-1 index.
    """
    parts = []
    for file_no in np.unique(index_rows['catalog_file'].to_numpy()):
        rows = index_rows.loc[index_rows['catalog_file'] == file_no, 'catalog_row'].to_numpy()
        table = _read_table(files[file_no])
        part = table.iloc[np.sort(rows)].reset_index(drop=True)
        del table
        parts.append(_normalise_names(part, id_col, tile_col, files[file_no]))
    out = parts[0] if len(parts) == 1 else pd.concat(parts, ignore_index=True)
    del parts
    return out


def _read_rows(path, rows):
    """Every column of one catalogue file, restricted to ``rows`` (in that order).

    Unlike ``_read_table``, multi-dimensional ``.npz`` arrays (e.g. ``(n, 2)``
    68 % intervals) are kept too, as long as their first axis is the row axis.
    ``.npz`` files are read one column at a time, so only one full column is in
    memory at once. Returns a dict ``{name: array}`` in the file's column order.
    """
    rows = np.asarray(rows, dtype=np.int64)
    if path.lower().endswith('.csv'):
        table = pd.read_csv(path)
        out = {c: table[c].to_numpy()[rows] for c in table.columns}
        del table
        return out

    out = {}
    with np.load(path, allow_pickle=True) as data:
        n_rows = None
        for key in data.files:              # the row count: length of the 1-D columns
            arr = data[key]
            if arr.ndim == 1:
                n_rows = arr.shape[0]
                break
        for key in data.files:
            arr = data[key]
            if arr.ndim >= 1 and arr.shape[0] == n_rows:
                out[key] = arr[rows]
            del arr
    return out


def gather_catalogue_columns(files, file_no, row_no, empty_from=()):
    """All catalogue columns of the galaxies given by ``(file_no, row_no)`` pairs.

    Returns a dict ``{name: array}`` whose rows follow the order of the pairs.
    With several files, a column missing from some of them is filled with NaN
    (numeric) or None (other types). ``empty_from`` lists file numbers used to
    get the column names and dtypes when there are no galaxies at all.
    """
    file_no = np.asarray(file_no)
    row_no = np.asarray(row_no, dtype=np.int64)
    n = len(file_no)
    out, filled = {}, {}
    sources = np.unique(file_no) if n else np.unique(np.asarray(empty_from, dtype=np.int64))[:1]
    for f in sources:
        pos = np.flatnonzero(file_no == f)
        cols = _read_rows(files[int(f)], row_no[pos])
        # Scatter this file's rows into their positions of the output arrays;
        # `filled` remembers which positions each column has received.
        for key, values in cols.items():
            if key not in out:
                out[key] = np.empty((n,) + values.shape[1:], dtype=values.dtype)
                filled[key] = np.zeros(n, dtype=bool)
            else:
                dtype = np.result_type(out[key].dtype, values.dtype)
                if dtype != out[key].dtype:          # e.g. longer strings in this file
                    out[key] = out[key].astype(dtype)
            out[key][pos] = values
            filled[key][pos] = True
        del cols

    for key, ok in filled.items():
        if not ok.all():                    # column missing in some files
            col = out[key]
            if col.dtype.kind in 'iufb':
                col = col.astype(np.float64)
                col[~ok] = np.nan
            else:
                col = col.astype(object)
                col[~ok] = None
            out[key] = col
    return out
