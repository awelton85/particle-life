#![windows_subsystem = "windows"]
fn main() {
    if let Err(e) = pl::app::run(pl::headless::Args(std::env::args().skip(1).collect())) {
        rfd::MessageDialog::new().set_level(rfd::MessageLevel::Error).set_title("Particle Life").set_description(&e).show();
        std::process::exit(1);
    }
}
