/* Minimal Python-3.7 bridge to the official ViennaRNA 2.6.4 C library.
 *
 * LEARNA's pinned TensorFlow 1.15 runtime requires Python 3.7, while the
 * ViennaRNA 2.6.4 PyPI wheel requires Python >=3.8.  This bridge calls only
 * the public ViennaRNA API used by LEARNA (vrna_fold), with the frozen model
 * settings applied on every call.
 */
#include <ViennaRNA/mfe.h>
#include <ViennaRNA/model.h>
#include <ViennaRNA/params/io.h>

const char *h131_vienna_version(void) {
  return "2.6.4";
}

float h131_vienna_fold(const char *sequence, char *structure) {
  temperature = 37.0;
  dangles = 2;
  vrna_params_load_RNA_Turner2004();
  return vrna_fold(sequence, structure);
}
