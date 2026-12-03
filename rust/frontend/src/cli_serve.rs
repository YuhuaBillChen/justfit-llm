//! Build the public local-serving configuration directly from the node preset.
use crate::cli::{digest, verify};
use serde_json::{json,Value};
use sha2::{Digest,Sha256};
use std::{collections::BTreeMap,path::{Path,PathBuf}};
type Result<T>=std::result::Result<T,Box<dyn std::error::Error>>;

fn absolute(path: &str) -> Result<PathBuf> {
    let path=if path=="~" {PathBuf::from(std::env::var_os("HOME").ok_or("HOME is missing")?)} else if let Some(tail)=path.strip_prefix("~/") {PathBuf::from(std::env::var_os("HOME").ok_or("HOME is missing")?).join(tail)} else {PathBuf::from(path)};
    Ok(if path.exists() {path.canonicalize()?}else{std::path::absolute(path)?})
}
fn size(text: &str) -> Result<u64> {
    let end=text.find(|ch:char|!ch.is_ascii_digit()).unwrap_or(text.len());
    let number:u64=text[..end].parse()?;
    let unit=match &text[end..] {""|"B"=>1,"K"|"KiB"=>1024,"M"|"MiB"=>1024*1024,"G"|"GiB"=>1024*1024*1024,_=>return Err(format!("invalid size: {text}").into())};
    number.checked_mul(unit).ok_or_else(||format!("size overflow: {text}").into())
}
/// Hub GGUF specs keep their ID; a local file is named by its stem.
fn gguf_name(source: &str) -> String {
    if source.starts_with('/') {Path::new(source).file_stem().map(|stem|stem.to_string_lossy().into_owned()).unwrap_or_else(||source.to_string())} else {source.to_string()}
}

/// `m6-16` is the m6 preset with its `memory_16` tier (16 GB Macs: Bonsai, smaller budget).
pub(crate) fn preset_node(name: &str) -> (&str,bool) {if name=="m6-16" {("m6",true)} else {(name,false)}}

fn memory_tier(root: &Path,node: &str) -> Result<Value> {
    let preset:Value=serde_json::from_slice(&std::fs::read(root.join(format!("config/nodes/{node}.json")))?)?;
    preset.get("memory_16").filter(|tier|tier.is_object()).cloned().ok_or_else(||format!("{node} has no 16 GB preset").into())
}

/// A node preset's `inkling` tier: Inkling 2 Mini's own environment, server
/// arguments and served names, used in place of the Qwen ones.
fn inkling_tier(root: &Path,node: &str) -> Result<Value> {
    let preset:Value=serde_json::from_slice(&std::fs::read(root.join(format!("config/nodes/{node}.json")))?)?;
    preset.get("inkling").filter(|tier|tier.is_object()).cloned().ok_or_else(||format!("{node} has no Inkling 2 Mini preset").into())
}
/// The model `justfit serve` uses without --model: the preset's `default_model`
/// ("inkling" selects Inkling 2 Mini), else the Qwen checkpoint.
fn default_model(root: &Path,node: &str) -> Result<&'static str> {
    let preset:Value=serde_json::from_slice(&std::fs::read(root.join(format!("config/nodes/{node}.json")))?)?;
    Ok(if preset.get("default_model").and_then(Value::as_str)==Some("inkling") {crate::model_install::INKLING_MODEL} else {crate::model_install::DEFAULT_MODEL})
}

fn preset(root: &Path,node: &str,small: bool,inkling: bool,model: &Path,port:u16,state: &Path,frontend: &Path,profile: Option<&Path>) -> Result<Value> {
    let mut preset:Value=serde_json::from_slice(&std::fs::read(root.join(format!("config/nodes/{node}.json")))?)?;
    if preset["schema"]!=2 || preset["node"]!=node {return Err("invalid node preset schema or identity".into());}
    if inkling {
        if small {return Err("Inkling 2 Mini needs a 24 GB Mac; the 16 GB preset serves Bonsai 2".into());}
        let tier=inkling_tier(root,node)?;
        for key in ["environment","server_arguments","served_model_names"] {preset[key]=tier.get(key).cloned().ok_or_else(||format!("Inkling preset missing {key}"))?;}
    }
    if small {
        let tier=memory_tier(root,node)?;
        for (key,value) in tier["environment"].as_object().ok_or("invalid 16 GB environment")? {preset["environment"][key]=value.clone();}
        let arguments=preset["server_arguments"].as_array_mut().ok_or("invalid node server arguments")?;
        for (flag,value) in tier["server_arguments"].as_object().ok_or("invalid 16 GB server arguments")? {
            let index=arguments.iter().position(|argument|argument==flag).ok_or_else(||format!("16 GB preset overrides a missing option: {flag}"))?;
            arguments[index+1]=value.clone();
        }
    }
    let command=preset["server_arguments"].as_array().ok_or("invalid node server arguments")?;
    let replacements=[("{release}",root.display().to_string()),("{model}",model.display().to_string()),("{port}",port.to_string()),("{cache}",state.join("cache").display().to_string())];
    let mut flags=BTreeMap::new();let mut index=0;
    while index<command.len() {
        let flag=command[index].as_str().ok_or("invalid node command argument")?;
        if ["--disable-ane","--persistent-cache","--no-webui"].contains(&flag) {flags.insert(flag.to_string(),String::new());index+=1;continue;}
        if !["--tokenizer","--model","--binary","--host","--port","--max-context","--max-memory","--host-reserve","--kv-format","--max-cache-disk","--cache-dir","--request-timeout"].contains(&flag) {return Err(format!("unsupported node option: {flag}").into());}
        let mut value=command.get(index+1).and_then(Value::as_str).ok_or("node option needs a value")?.to_string();
        for (key,text) in &replacements {value=value.replace(key,text);}
        if flags.insert(flag.to_string(),value).is_some() {return Err(format!("duplicate node option: {flag}").into());}
        index+=2;
    }
    let get=|key:&str|flags.get(key).map(String::as_str);
    let required=|key:&str|->Result<String>{get(key).map(str::to_string).ok_or_else(||format!("node option missing: {key}").into())};
    let reserve=size(get("--host-reserve").unwrap_or("0"))?;
    let mut native=vec![required("--binary")?,"serve-native".into(),model.display().to_string(),get("--max-context").unwrap_or("auto").into(),match get("--max-memory"){Some(v)=>size(v)?.to_string(),None=>"auto".into()}];
    if let Some(value)=get("--max-cache-disk") {native.push(size(value)?.to_string());}
    if flags.contains_key("--persistent-cache") {native.extend(["--cache-dir".into(),required("--cache-dir")?]);}
    if get("--host-reserve").is_some() {native.extend(["--host-reserve".into(),reserve.to_string()]);}
    if let Some(value)=get("--kv-format").filter(|v|*v!="int8") {native.extend(["--kv-format".into(),value.into()]);}
    if flags.contains_key("--disable-ane") {native.extend(["--ane".into(),"off".into()]);}
    let mut vision=json!({"command":[frontend,"media-driver"],"model_root":model,"profile":profile,"host_reserve":reserve.max(1)});
    if let Some(profile)=profile {
        if reserve==0 {return Err("ANE vision requires an explicit positive host reserve".into());}
        let worker=root.join("source/build/JustFitVision.app/Contents/MacOS/justfit-ane-worker");
        if !worker.is_file() {return Err("native ANE worker missing; install the matching native vision runtime".into());}
        let build=std::process::Command::new("/usr/bin/sw_vers").arg("-buildVersion").output()?;
        if !build.status.success() {return Err("cannot identify macOS build".into());}
        let hash=format!("{:x}",Sha256::digest(format!("{}{}{}",digest(profile)?,digest(&worker)?,String::from_utf8(build.stdout)?).as_bytes()));
        let home=PathBuf::from(std::env::var_os("HOME").ok_or("HOME is missing")?).join("Library/Application Support/JustFit");
        vision["native_worker"]=json!(worker);
        vision["native_catalog"]=json!(home.join("native-vision").join(hash).join("native-catalog.json"));
        vision["native_cache_home"]=json!(home.join("native-home"));
        vision["native_prepare"]=json!(true);
    }
    let mut config=json!({"tokenizer":required("--tokenizer")?,"model":required("--model")?,"native":native,"host":get("--host").unwrap_or("127.0.0.1"),"port":port,"allowed_hosts":[],"allowed_origins":[],"max_request_bytes":128*1024*1024,"queue_size":32,"webui":!flags.contains_key("--no-webui"),"served_model_names":preset.get("served_model_names").cloned().unwrap_or(json!([])),"announce_served_name":false,"default_reasoning_effort":null,"max_image_pixels":crate::media::MAX_PIXELS,"request_timeout":get("--request-timeout").map(str::parse::<f64>).transpose()?,"vision":vision});
    let pdfium=root.join("source/build/libpdfium.dylib");
    if pdfium.is_file() {config["documents"]=json!({"library":pdfium,"zlib":"/usr/lib/libz.dylib"});}
    let mut environment=preset["environment"].as_object().ok_or("invalid node environment")?.clone();
    if environment.values().any(|value|!value.is_string()) {return Err("node environment values must be strings".into());}
    environment.insert("DASH_APC_DIR".into(),json!(state.join("cache")));
    environment.insert("ANE_METER_DIR".into(),json!(state.join("ane-meter")));
    environment.insert("JUSTFIT_VERIFY16_LIBRARY".into(),json!(root.join("source/build/justfit-verify16.metallib")));
    if let Some(profile)=profile {environment.insert("JUSTFIT_ANE_VISION_PROFILE".into(),json!(profile));}
    Ok(json!({"config":config,"environment":environment,"cwd":root.join("source")}))
}
/// The inherited variables `justfit serve` drops before applying the preset environment: the preset owns every engine
/// switch. Kept: JUSTFIT_CRASH_TRACE and the documented user switch JUSTFIT_LOOP_DETECT (2.8.1: =0 turns thinking-loop
/// detection off; dropped, the switch only worked for a frontend started without the CLI).
fn scrubbed(name: &str) -> bool {
    (["JUSTFIT_","DASH_","MLX_","APC_","ANE_"].iter().any(|prefix|name.starts_with(prefix)) && !["JUSTFIT_CRASH_TRACE","JUSTFIT_LOOP_DETECT"].contains(&name)) || name=="PYTHONPATH" || name=="PYTHONHOME"
}
pub fn run(args: &[String]) -> Result<()> {
    let original_args=args;
    let (filtered,options)=crate::serve_options::Options::parse(args)?;
    if options.key_on_command_line&&!args.iter().any(|v|v=="--dry-run"){
        use std::os::unix::process::CommandExt;
        let mut command=std::process::Command::new(std::env::current_exe()?);command.arg("serve").args(options.scrub_key_args(args));
        if let Some(key)=options.key(){command.env("JUSTFIT_API_KEY",key);}
        return Err(command.exec().into());
    }
    let args=filtered.as_slice();
    let mut flags=BTreeMap::new();let mut ane_bundles=vec![];let mut ane_pins=vec![];let mut dry=false;let mut no_ane=false;let mut ane_compile=false;let mut language_only=false;let mut offline=false;let mut index=0;
    while index<args.len() {
        let flag=args[index].as_str();
        if flag=="--dry-run" {dry=true;index+=1;continue;}
        if flag=="--language-only" {language_only=true;index+=1;continue;}
        if flag=="--offline" {offline=true;index+=1;continue;}
        if flag=="--no-ane-vision" {no_ane=true;index+=1;continue;}
        if flag=="--ane-compile" {ane_compile=true;index+=1;continue;}
        if !["--project","--node","--model","--revision","--draft-model","--mmproj","--jobs","--metal-bin","--port","--state-dir","--vision-profile","--runtime-bundle","--runtime-manifest","--runtime-sha256","--ane-bundle","--ane-sha256","--ane-manifest","--ane-manifest-sha256"].contains(&flag) {return Err(format!("unknown serve option: {flag}").into());}
        let value=args.get(index+1).ok_or_else(||format!("{flag} needs a value"))?;
        if flag=="--ane-bundle"{ane_bundles.push(value.clone());}else if flag=="--ane-sha256"{ane_pins.push(value.clone());}else if flags.insert(flag,value.as_str()).is_some() {return Err(format!("duplicate serve option: {flag}").into());}
        index+=2;
    }
    let root=match flags.get("--project") {Some(path)=>absolute(path)?,None=>crate::cli::default_project()?};
    let node=match flags.get("--node"){Some(node)=>*node,None=>crate::cli::detect_preset()?};
    if !["m4","m5","m6","m6-16"].contains(&node) {return Err("node must be m4, m5, m6 or m6-16".into());}
    let (node,small)=preset_node(node);
    // On a first start the workspace does not exist yet: read the preset from the installed payload.
    let preset_root=if root.exists(){root.clone()}else{crate::cli::payload_root()?};
    let small_model=if small {Some(memory_tier(&preset_root,node)?["model"].as_str().ok_or("invalid 16 GB model")?.to_string())} else {None};
    // `--model inkling` names Inkling 2 Mini; without --model the preset's default applies.
    let model_spec=match flags.get("--model").copied() {Some("inkling")=>crate::model_install::INKLING_MODEL,Some(spec)=>spec,None=>match small_model.as_deref() {Some(spec)=>spec,None=>default_model(&preset_root,node)?}};
    let revision=flags.get("--revision").copied();
    if revision.is_some_and(|value|!crate::model_install::safe_path(value)){return Err("invalid model revision".into());}
    let jobs:usize=flags.get("--jobs").copied().unwrap_or("4").parse().map_err(|_|"--jobs must be positive")?;
    if jobs==0{return Err("--jobs must be positive".into());}
    let environment_port=std::env::var("JUSTFIT_PORT").unwrap_or_else(|_|"8000".into());
    let port:u16=flags.get("--port").copied().unwrap_or(&environment_port).parse()?;
    let state=match flags.get("--state-dir") {Some(path)=>absolute(path)?,None=>root.join("local-state").join(node)};
    let ane_manifest=flags.get("--ane-manifest").copied();let ane_manifest_pin=flags.get("--ane-manifest-sha256").copied();
    crate::ane_bundle::validate_options(&ane_bundles,&ane_pins,ane_manifest,ane_manifest_pin)?;
    let ane_requested=!ane_bundles.is_empty()||ane_manifest.is_some();
    if language_only&&(flags.contains_key("--vision-profile")||ane_requested){return Err("--language-only cannot load vision assets or a vision profile".into());}
    if language_only{no_ane=true;}
    if ane_compile&&no_ane{return Err("--ane-compile cannot be combined with --no-ane-vision or --language-only".into());}
    if no_ane && (flags.contains_key("--vision-profile")||ane_requested) {return Err("--no-ane-vision cannot be combined with ANE vision assets or a profile".into());}
    if flags.contains_key("--vision-profile")&&ane_requested{return Err("choose an existing vision profile or precompiled ANE assets".into());}
    let bundle=flags.get("--runtime-bundle");let manifest=flags.get("--runtime-manifest");let pin=flags.get("--runtime-sha256");
    let provisioning=bundle.is_some()||manifest.is_some()||pin.is_some();
    if provisioning && (bundle.is_some()==manifest.is_some() || pin.is_none()) {return Err("choose one --runtime-bundle or --runtime-manifest with --runtime-sha256".into());}
    if let Some(pin)=pin {crate::download::digest(pin)?;}
    if !root.exists() {
        if dry {return Err(format!("workspace {} does not exist; run without --dry-run to create it",root.display()).into());}
        crate::cli::initialize(&crate::cli::payload_root()?,&root)?;
    }
    let root=root.canonicalize()?;verify(&root)?;
    let automatic=root.join("local-state/ane").join(node).join("qualified/tiered.json");
    let mut profile=if no_ane {None}else if let Some(path)=flags.get("--vision-profile") {Some(absolute(path)?)}else{automatic.is_file().then_some(automatic)};
    let frontend=std::env::current_exe()?;
    if dry {let model=absolute(model_spec)?;let inkling=model_spec==crate::model_install::INKLING_MODEL;if inkling{profile=None;}let mut plan=preset(&root,node,small,inkling,&model,port,&state,&frontend,profile.as_deref())?;if language_only{plan["config"]["vision"]=Value::Null;}else if inkling{for (key,value) in inkling_tier(&root,node)?["vision_environment"].as_object().ok_or("Inkling preset missing vision_environment")?{plan["environment"][key]=value.clone();}}options.apply(&mut plan,true)?;println!("{}",serde_json::to_string_pretty(&plan)?);return Ok(());}
    crate::cli_platform::require_mac()?;
    if let Some(path)=bundle {crate::runtime_bundle::install(&root,&absolute(path)?,pin.unwrap())?;}
    if let Some(url)=manifest {crate::runtime_bundle::fetch_and_install(&root,url,pin.unwrap())?;}

    if provisioning && !crate::cli_build::is_built(&root){return Err("prebuilt runtime receipt verification failed".into());}
    if !provisioning && !crate::cli_build::is_built(&root){
        if let Ok(payload)=crate::cli::payload_root(){crate::runtime_bundle::install_bundled(&root,&payload)?;}
    }
    if !crate::cli_build::is_built(&root){
        let mut options=vec!["--project".into(),root.to_str().ok_or("non-UTF8 build workspace")?.into(),"--jobs".into(),jobs.to_string()];
        if let Some(path)=flags.get("--metal-bin"){options.extend(["--metal-bin".into(),(*path).into()]);}
        crate::cli_build::run_cli(&options)?;
    }
    let receipt:Value=serde_json::from_slice(&std::fs::read(root.join("build-receipt.json"))?)?;
    if receipt["source_manifest_sha256"]!=digest(&root.join("package-manifest.json"))? {return Err("runtime receipt does not match source manifest".into());}
    let outputs=receipt["outputs"].as_object().ok_or("runtime receipt has no outputs")?;
    for name in crate::cli_build::OUTPUTS {
        let path=root.join(name);
        if path.symlink_metadata()?.file_type().is_symlink() || outputs.get(name).and_then(Value::as_str)!=Some(digest(&path)?.as_str()) {return Err(format!("runtime output digest mismatch: {name}").into());}
    }
    let installed=root.join("source/build/justfit-rs");
    if digest(&installed)?!=digest(&frontend)? {
        // Replace the bootstrap process after validating the complete runtime.
        // Provisioning flags are consumed once; the installed frontend validates
        // its own receipt again before opening any HTTP listener.
        use std::os::unix::process::CommandExt;
        let mut command=std::process::Command::new(&installed);command.arg("serve");
        let mut index=0;
        while index<original_args.len() {
            if ["--runtime-bundle","--runtime-manifest","--runtime-sha256"].contains(&original_args[index].as_str()) {index+=2;}else{command.arg(&original_args[index]);index+=1;}
        }
        return Err(command.exec().into());
    }
    if offline{std::env::set_var("HF_HUB_OFFLINE","1");}
    let held=crate::model_install::resolve_for_serve_options(&root,model_spec,revision,flags.get("--draft-model").copied(),flags.get("--mmproj").copied(),language_only)?;
    let model=held.path.clone();
    let _model_hold=held;
    let media_enabled=!language_only&&if model.join("model.json").is_file(){crate::source_mlx::read_json(&model.join("model.json"))?["vision_format"]!="none"}else{true};
    if !media_enabled{if ane_requested||flags.contains_key("--vision-profile"){return Err("text-only model cannot load ANE vision assets or profile".into());}profile=None;}

    let target_only=model.join("model.json").is_file()&&crate::source_mlx::read_json(&model.join("model.json"))?["family"]=="Inkling-2-Mini";
    let inkling=target_only;
    // Inkling's vision runs on the GPU: no packed or precompiled ANE vision assets.
    if inkling {if ane_requested||flags.contains_key("--vision-profile"){return Err("Inkling 2 Mini has no ANE vision assets".into());}profile=None;}
    for name in ["target","draft","tokenizer"] {if name=="draft"&&target_only{continue;} if !model.join(name).is_dir() {return Err(format!("model directory must contain {name}/").into());}}
    let native_vision=media_enabled&&(model.join("vision/model.bin").is_file()||model.join("model.json").is_file());
    if !native_vision {
        if ane_requested||flags.contains_key("--vision-profile"){return Err("this source model does not support packed ANE vision assets".into());}
        profile=None;
    }
    let delivery=if native_vision&&!inkling&&!no_ane&&!ane_requested&&profile.is_none() {
        crate::ane_distribution::discover(&root,node,&model,ane_compile)?
    }else{None};
    if delivery.is_some(){profile=None;}
    if native_vision&&!inkling&&(ane_requested||(!no_ane&&profile.is_none()&&delivery.is_none())){
        if let Some(prepared)=crate::ane_bundle::install_options(&root,node,&model,&ane_bundles,&ane_pins,ane_manifest,ane_manifest_pin)?{profile=Some(prepared);}
    }
    let mut plan=preset(&root,node,small,inkling,&model,port,&state,&frontend,profile.as_deref())?;
    if inkling&&media_enabled {
        let tier=inkling_tier(&root,node)?;
        for (key,value) in tier["vision_environment"].as_object().ok_or("Inkling preset missing vision_environment")? {plan["environment"][key]=value.clone();}
    }
    if let Some(delivery)=delivery{
        let worker=root.join("source/build/JustFitVision.app/Contents/MacOS/justfit-ane-worker");
        if !worker.is_file(){return Err("native ANE worker missing from runtime".into());}
        let profile=crate::ane_distribution::profile(&delivery)?;
        let vision=&mut plan["config"]["vision"];
        vision["profile"]=json!(profile);
        vision["native_catalog"]=json!(crate::ane_distribution::catalog(&delivery,&worker)?);
        vision["native_worker"]=json!(worker);
        vision["native_cache_home"]=json!(PathBuf::from(std::env::var_os("HOME").ok_or("HOME is missing")?).join("Library/Application Support/JustFit/native-home"));
        vision["native_prepare"]=json!(true);
        vision["native_distribution"]=serde_json::to_value(delivery)?;
    }
    if !media_enabled{plan["config"]["vision"]=Value::Null;}
    if !model_spec.starts_with(['/', '.', '~'])&&!std::path::Path::new(model_spec).is_dir(){plan["config"]["model"]=json!(model_spec);}
    let record=if model.join("model.json").is_file(){Some(crate::source_mlx::read_json(&model.join("model.json"))?)}else{None};
    if let Some(source)=record.as_ref().filter(|record|record["target_format"]=="gguf").and_then(|record|record["model"].as_str()) {
        // The preset names the MLX checkpoint and its Splash alias; a GGUF model reports its own name.
        plan["config"]["served_model_names"]=json!([]);
        if plan["config"]["model"]==crate::model_install::DEFAULT_MODEL {plan["config"]["model"]=json!(gguf_name(source));}
    }
    if inkling {
        // Inkling answers as its preset's served names; a Hub spec is accepted as an alias.
        let tier=inkling_tier(&root,node)?;
        let mut names=tier["served_model_names"].as_array().cloned().unwrap_or_default();
        let primary=names.first().cloned().ok_or("Inkling preset names no served model")?;
        if !model_spec.starts_with(['/', '.', '~'])&&model_spec!="inkling"&&!names.contains(&json!(model_spec)) {names.push(json!(model_spec));}
        plan["config"]["model"]=primary;plan["config"]["served_model_names"]=json!(names);
    }
    options.apply(&mut plan,false)?;
    for name in ["cache","ane-meter"] {std::fs::create_dir_all(state.join(name))?;}
    for (name,_) in std::env::vars_os() {
        if scrubbed(&name.to_string_lossy()) {std::env::remove_var(name);}
    }
    for (name,value) in plan["environment"].as_object().unwrap() {std::env::set_var(name,value.as_str().unwrap());}
    std::env::set_current_dir(root.join("source"))?;
    let config=serde_json::from_value(plan["config"].clone())?;
    tokio::runtime::Builder::new_multi_thread().enable_all().worker_threads(2).build()?.block_on(crate::http::serve(config))
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_loop_detect_switch_survives_the_environment_scrub() {
        assert!(!super::scrubbed("JUSTFIT_LOOP_DETECT"));
        assert!(!super::scrubbed("JUSTFIT_CRASH_TRACE"));
        for name in ["JUSTFIT_TREE","INKLING_X_UNUSED_BY_SCRUB_TEST","DASH_APC_DIR","MLX_X","APC_X","ANE_X","PYTHONPATH","PYTHONHOME"] {
            assert_eq!(super::scrubbed(name), !name.starts_with("INKLING_"), "{name}");
        }
    }
    #[test]
    fn gguf_models_report_their_own_name() {
        assert_eq!(super::gguf_name("/models/Ternary-Bonsai-2-27B-PTQ1_0.gguf"),"Ternary-Bonsai-2-27B-PTQ1_0");
        assert_eq!(super::gguf_name("prism-ml/Ternary-Bonsai-2-27B-gguf:PTQ1_0"),"prism-ml/Ternary-Bonsai-2-27B-gguf:PTQ1_0");
    }
    /// The shipped presets: Inkling replaces the Qwen environment, arguments and
    /// names and is the 24 GB default; the 16 GB tier keeps Bonsai 2.
    #[test]
    fn inkling_tier_replaces_the_qwen_preset_and_is_the_24gb_default() {
        use std::path::Path;
        let root=Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let (model,state,frontend)=(Path::new("/m"),Path::new("/s"),Path::new("/f"));
        for node in ["m4","m5","m6"] {
            assert_eq!(super::default_model(&root,node).unwrap(),crate::model_install::INKLING_MODEL);
            let qwen=super::preset(&root,node,false,false,model,8000,state,frontend,None).unwrap();
            let inkling=super::preset(&root,node,false,true,model,8000,state,frontend,None).unwrap();
            let env=inkling["environment"].as_object().unwrap();
            assert!(env.contains_key("INKLING_DFLASH_TREE")&&env.contains_key("INKLING_Q4_LMHEAD"),"{node}");
            assert!(!env.contains_key("JUSTFIT_COMPACT_GDN")&&!env.contains_key("INKLING_IMAGE_ENCODER"),"{node}");
            assert!(qwen["environment"].as_object().unwrap().keys().all(|k|!k.starts_with("INKLING_")),"{node}");
            assert_eq!(inkling["config"]["model"],"Inkling-2-Mini");
            assert_eq!(inkling["config"]["served_model_names"],serde_json::json!(["Inkling-2-Mini"]));
            let native=inkling["config"]["native"].as_array().unwrap();
            assert_eq!(native[3],"auto","{node}: Inkling serves its full context by default");
            assert_eq!(native[4],"23084400640");assert!(native.windows(2).any(|w|w[0]=="--ane"&&w[1]=="off"));
            assert!(native.windows(2).any(|w|w[0]=="--kv-format"&&w[1]=="tq4"));
            assert!(super::preset(&root,node,true,true,model,8000,state,frontend,None).is_err());
        }
    }
}
