import 'dart:ffi';
import 'dart:io';
import 'package:path/path.dart' as p;

void main() {
  try {
    final libPath = p.join(Directory.current.path, 'libpose_landmarker.dylib');
    print('Attempting to load: $libPath');
    final dylib = DynamicLibrary.open(libPath);
    print('SUCCESS: Library loaded!');
  } catch (e) {
    print('ERROR: $e');
    exit(1);
  }
}
