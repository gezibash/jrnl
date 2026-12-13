//go:build offline

package main

import "embed"

// build-offline.sh stages only these two pinned files for the offline build.
//
//go:embed model.onnx tokenizer.json
var modelFiles embed.FS

func init() {
	bundledModel = modelFiles
}
