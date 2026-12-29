//! Benchmarks, physics self-test and still images from the command line.
fn main() {
    let a = pl::headless::Args(std::env::args().skip(1).collect());
    if let Err(e) = pl::headless::run(&a) { eprintln!("error: {e}"); std::process::exit(1); }
}
