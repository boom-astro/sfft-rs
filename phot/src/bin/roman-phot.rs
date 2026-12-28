//! `forced-phot` under the name that jobs for Roman images call it by.

fn main() -> Result<(), Box<dyn std::error::Error>> {
    phot::run()
}
