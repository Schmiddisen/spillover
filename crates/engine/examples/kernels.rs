//! Times kernels against the built-in ones, and compares every bit they write.
//!
//! kernels <folder with .wgsl files, or -> [part of a case's name, or all] [rounds] [seconds a round]
//!
//! The folder holds other versions of shaders in `src/gpu`, under the same names. With -,
//! the built-in ones run against themselves, which shows the noise. SPILLOVER_GPU picks the
//! GPU by part of its name, SPILLOVER_PLAIN=half gives up matrix units.

use std::path::Path;

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let folder = a.first().filter(|f| *f != "-").map(Path::new);
    let (gpu, name) = spillover_engine::Gpu::open().expect("a GPU opens");
    println!("{name}, {}", gpu.about());
    println!("{:22} {:>9} {:>9} {:>7} {:>9}  bits", "case", "now ms", "tried ms", "faster", "GMAC/s");
    let mut total = [0.0; 2];
    let mut wrong = 0;
    gpu.compare(folder, a.get(1).map_or("", |v| if v == "all" { "" } else { v }), a.get(2).map_or(5, |v| v.parse().expect("a number")), a.get(3).map_or(0.05, |v| v.parse().expect("seconds")), &mut |f| {
        let [now, tried] = f.seconds;
        total[0] += now;
        total[1] += tried;
        let same = match (&f.trouble, f.differ) {
            (Some(e), _) => format!("BROKEN: {}", e.lines().take(3).collect::<Vec<_>>().join(" ")),
            (None, 0) => "same".into(),
            (None, n) => format!("{n} of {} DIFFER", f.numbers),
        };
        wrong += (same != "same") as usize;
        println!("{:22} {:9.3} {:9.3} {:6.2}x {:9.0}  {same}, {:016x}", f.name, now * 1e3, tried * 1e3, now / tried, f.work / tried / 1e9, f.print);
    });
    println!("{:22} {:9.3} {:9.3} {:6.2}x", "all", total[0] * 1e3, total[1] * 1e3, total[0] / total[1]);
    if wrong > 0 {
        println!("{wrong} cases are not bit-identical");
        std::process::exit(1);
    }
}
