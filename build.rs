use std::{env, fs, path::PathBuf, process::Command};

// Compiles every shader variant with the Vulkan SDK's glslc and embeds the SPIR-V.
fn main() {
    println!("cargo:rerun-if-changed=shaders");
    println!("cargo:rerun-if-env-changed=VULKAN_SDK");
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let glslc = env::var("VULKAN_SDK").map(|p| format!("{p}/Bin/glslc.exe")).unwrap_or("glslc".into());
    let variants: [(&str, &[&str]); 4] = [("", &[]), ("_3", &["-DD3"]), ("_e", &["-DENERGY"]), ("_3e", &["-DD3", "-DENERGY"])];
    let mut table = String::from("pub static SPIRV: &[(&str, &[u8])] = &[\n");
    let mut jobs = vec![];
    for f in fs::read_dir("shaders").unwrap() {
        let p = f.unwrap().path();
        let name = p.file_name().unwrap().to_str().unwrap().to_string();
        if name == "common.glsl" { continue; }
        for (suffix, defs) in variants {
            let o = out.join(format!("{name}{suffix}.spv"));
            let child = Command::new(&glslc).args(["--target-env=vulkan1.3", "-O"]).args(defs).arg(&p).arg("-o").arg(&o).spawn().expect("glslc not found: install the Vulkan SDK");
            jobs.push((child, format!("{name}{suffix}")));
            table += &format!("(\"{name}{suffix}\", include_bytes!(r\"{}\")),\n", o.display());
        }
    }
    for (mut c, n) in jobs { assert!(c.wait().unwrap().success(), "shader {n} failed"); }
    fs::write(out.join("spirv.rs"), table + "];\n").unwrap();
}
