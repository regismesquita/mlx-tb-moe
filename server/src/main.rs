use clap::{Parser, Subcommand};
use rayon::prelude::*;
use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;
use tb_weight_srv::{index::WeightIndex, net, server};

static STOP: AtomicBool = AtomicBool::new(false);

extern "C" fn stop(_: libc::c_int) {
    STOP.store(true, Ordering::Relaxed);
}

fn signals() -> io::Result<()> {
    // The handler only sets an atomic. The accept loop owns socket shutdown and joins its workers.
    unsafe {
        let mut action: libc::sigaction = std::mem::zeroed();
        action.sa_sigaction = stop as *const () as libc::sighandler_t;
        libc::sigemptyset(&mut action.sa_mask);
        for signal in [libc::SIGINT, libc::SIGTERM] {
            if libc::sigaction(signal, &action, std::ptr::null_mut()) != 0 {
                return Err(io::Error::last_os_error());
            }
        }
    }
    Ok(())
}

#[derive(Parser)]
#[command(version, about)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Serve an immutable checkpoint over TBMOE v1.
    Serve {
        #[arg(long, short)]
        model: PathBuf,
        #[arg(long, default_value = "127.0.0.1:9555")]
        bind: String,
        /// Use positional reads exclusively.
        #[arg(long)]
        pread: bool,
    },
    /// Print the HELLO manifest for a checkpoint.
    Inspect {
        #[arg(long, short)]
        model: PathBuf,
    },
    /// Measure local expert slab read throughput.
    BenchLocal {
        #[arg(long, short)]
        model: PathBuf,
        #[arg(long)]
        layer: Option<u16>,
        #[arg(long, default_value_t = 6)]
        experts: usize,
        #[arg(long, default_value_t = 10)]
        iterations: usize,
        #[arg(long)]
        pread: bool,
    },
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    match Cli::parse().command {
        Command::Serve { model, bind, pread } => {
            signals()?;
            let index = Arc::new(WeightIndex::open(model, !pread)?);
            let listener = net::listen(net::parse_addr(&bind)?)?;
            eprintln!("listening on {}", listener.local_addr()?);
            server::run(listener, index, &STOP)?;
        }
        Command::Inspect { model } => {
            let index = WeightIndex::open(model, false)?;
            println!("{}", serde_json::to_string_pretty(&index.manifest)?);
        }
        Command::BenchLocal {
            model,
            layer,
            experts,
            iterations,
            pread,
        } => {
            let index = WeightIndex::open(model, !pread)?;
            let layer = if let Some(id) = layer {
                index.layer(id).ok()
            } else {
                index.manifest.layers.first()
            }
            .ok_or("no matching expert layer")?;
            if iterations == 0 || experts == 0 || experts as u64 > layer.num_experts {
                return Err("invalid expert count or iteration count".into());
            }
            let mut work = Vec::new();
            for expert in 0..experts as u64 {
                for field in &layer.tensors {
                    let span = index.manifest.tensors[field.key_id as usize]
                        .row(expert)
                        .map_err(|status| format!("invalid slab: {status:?}"))?;
                    work.push((span, vec![0; span.len]));
                }
            }
            let start = Instant::now();
            for _ in 0..iterations {
                work.par_iter_mut()
                    .try_for_each(|(span, dst)| index.read_into(*span, dst))?;
            }
            let seconds = start.elapsed().as_secs_f64();
            let bytes =
                work.iter().map(|(span, _)| span.len as f64).sum::<f64>() * iterations as f64;
            println!(
                "layer={} experts={} iterations={} {:.3} GB/s {:.3} ms/batch",
                layer.layer_id,
                experts,
                iterations,
                bytes / seconds / 1e9,
                seconds * 1000.0 / iterations as f64
            );
        }
    }
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("tb-weight-srv: {error}");
        std::process::exit(1);
    }
}
