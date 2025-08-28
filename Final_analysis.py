import pandas as pd
import matplotlib.pyplot as plt

# ==== Load data from Excel ====
file_path = r"D:\BSD- MY Degree\Semester-8\DPS-921\Final_results.xlsx"
seq_df = pd.read_excel(file_path, sheet_name="sequential")
omp_df = pd.read_excel(file_path, sheet_name="OMP")
mpi_df = pd.read_excel(file_path, sheet_name="mpi")
cuda_df = pd.read_excel(file_path, sheet_name="cuda")

# === Convert N column to numeric ===
def convert_N(df):
    df['N'] = df['N'].astype(str) \
        .str.replace('M', 'e6', regex=False) \
        .str.replace('B', 'e9', regex=False) \
        .astype(float)
    return df

seq_df = convert_N(seq_df)
omp_df = convert_N(omp_df)
mpi_df = convert_N(mpi_df)
cuda_df = convert_N(cuda_df)

# === Clean numeric columns ===
for df in [seq_df, omp_df, mpi_df, cuda_df]:
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')

# === Sequential ===
plt.figure()
plt.plot(seq_df['N'], seq_df['Time (ms)'], marker='o', label="Sequential")
plt.xlabel("N")
plt.ylabel("Time (ms)")
plt.title("Sequential Performance")
plt.legend()
plt.grid(True)
plt.savefig("sequential.png", dpi=300)
plt.show()

# === OMP: best per N ===
omp_best = omp_df.loc[omp_df.groupby('N')['Time (ms)'].idxmin()]
plt.figure()
for threads in sorted(omp_df['Threads'].dropna().unique()):
    subset = omp_df[omp_df['Threads'] == threads]
    plt.plot(subset['N'], subset['Time (ms)'], marker='o', label=f"{threads} threads")
plt.xlabel("N")
plt.ylabel("Time (ms)")
plt.title("OpenMP Performance by Threads")
plt.legend()
plt.grid(True)
plt.savefig("omp_threads.png", dpi=300)
plt.show()

# === MPI: best per N ===
mpi_best = mpi_df.loc[mpi_df.groupby('N')['Time (ms)'].idxmin()]
plt.figure()
for procs in sorted(mpi_df['Processes'].dropna().unique()):
    subset = mpi_df[mpi_df['Processes'] == procs]
    plt.plot(subset['N'], subset['Time (ms)'], marker='o', label=f"{procs} processes")
plt.xlabel("N")
plt.ylabel("Time (ms)")
plt.title("MPI Performance by Processes")
plt.legend()
plt.grid(True)
plt.savefig("mpi_processes.png", dpi=300)
plt.show()

# === CUDA ===
plt.figure()
plt.plot(cuda_df['N'], cuda_df['Time (ms)'], marker='o', label="CUDA")
plt.xlabel("N")
plt.ylabel("Time (ms)")
plt.title("CUDA Performance")
plt.legend()
plt.grid(True)
plt.savefig("cuda.png", dpi=300)
plt.show()

# === Merge best results ===
final_df = seq_df[['N', 'Time (ms)']].rename(columns={'Time (ms)': 'Sequential'}) \
    .merge(omp_best[['N', 'Time (ms)']].rename(columns={'Time (ms)': 'OpenMP'}), on='N', how='inner') \
    .merge(mpi_best[['N', 'Time (ms)']].rename(columns={'Time (ms)': 'MPI'}), on='N', how='inner') \
    .merge(cuda_df[['N', 'Time (ms)']].rename(columns={'Time (ms)': 'CUDA'}), on='N', how='inner')

# === Calculate speedups ===
for col in ['OpenMP', 'MPI', 'CUDA']:
    final_df[f"Speedup_{col}"] = final_df['Sequential'] / final_df[col]

# Save table to Excel
final_df.to_excel("final_comparison_results.xlsx", index=False)

# === Final comparison plot ===
plt.figure()
for col in ['Sequential', 'OpenMP', 'MPI', 'CUDA']:
    plt.plot(final_df['N'], final_df[col], marker='o', label=col)
plt.xlabel("N")
plt.ylabel("Time (ms)")
plt.title("Best Implementation Comparison")
plt.legend()
plt.grid(True)
plt.savefig("final_comparison.png", dpi=300)
plt.show()
