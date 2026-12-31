//! What this computer is, and how long it is expected to take.

use spillover_engine::{Device, Machine, Model};

fn main() {
    for device in [Device::Auto, Device::Cpu] {
        let m = Machine::measure(device, None);
        println!("{m:?}");
        for model in Model::ALL {
            for q in model.qualities() {
                println!(
                    "  {} {}: {:.0} s for three minutes",
                    model.title(),
                    q.name(),
                    m.seconds(model, *q, 180.0)
                );
            }
        }
    }
}
